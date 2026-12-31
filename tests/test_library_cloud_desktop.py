"""Desktop Library cloud UI (library_cloud_ui + the epub_library / translator_gui wiring): Library
settings, Share, "Sync to Drive now" and the compile hooks. Everything runs against the local fake
Google / Gofile servers of test_cloud_drive_core; nothing talks to Google or a hosting site."""

import os
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("GLOSSARION_HTTP_LOG", "0")

import pytest

pytest.importorskip("PySide6")

SRC = Path(__file__).resolve().parents[1] / "src"
HERE = Path(__file__).resolve().parent
for entry in (str(SRC), str(HERE)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from PySide6.QtCore import QCoreApplication, QEvent, QEventLoop, QPoint  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QMenu  # noqa: E402

import drive_sync_core as dsc  # noqa: E402
import epub_library  # noqa: E402
import library_cloud as lc  # noqa: E402
import library_cloud_ui as ui  # noqa: E402
import library_core  # noqa: E402
import library_covers  # noqa: E402
import share_hosting as sh  # noqa: E402
from test_cloud_drive_core import FakeGofile, FakeGoogle, _browser, no_builtin_google_client  # noqa: E402,F401


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """Never the real Library, output root, config folder or encryption key file."""
    library = tmp_path / "_isolated" / "Library"
    output = tmp_path / "_isolated" / "Output"
    library.mkdir(parents=True)
    output.mkdir(parents=True)
    monkeypatch.setenv("GLOSSARION_LIBRARY_DIR", str(library))
    monkeypatch.setenv("OUTPUT_DIRECTORY", str(output))
    for module in (library_core, epub_library):
        monkeypatch.setattr(module, "_default_output_root", lambda: str(output))
    monkeypatch.setattr(library_covers, "_COVER_CACHE_DIR_OVERRIDE", str(tmp_path / "_isolated" / "covers"))
    import app_paths

    monkeypatch.setattr(app_paths, "CONFIG_FILE", str(tmp_path / "_isolated" / "config.json"))
    monkeypatch.setattr(lc, "_INSTANCE", None)
    yield
    current = lc._INSTANCE
    if current is not None:
        current.shutdown()
    lc.uninstall_compile_hook()


@pytest.fixture(autouse=True)
def delete_widgets_after_test(qapp):
    """The app opens these dialogs with WA_DeleteOnClose; the tests build them directly, so a closed
    dialog (and its combo popups and menus) lived to the end of the session and was destroyed after
    the QApplication. On Linux CI that crashed the interpreter at exit, after every test had passed."""
    before = list(qapp.topLevelWidgets())
    yield
    for widget in qapp.topLevelWidgets():
        if any(widget is known for known in before):
            continue
        widget.close()
        widget.deleteLater()
    for _ in range(3):
        qapp.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


@pytest.fixture
def google():
    fake = FakeGoogle()
    yield fake
    fake.close()


@pytest.fixture
def box(monkeypatch):
    from cryptography.fernet import Fernet

    import api_key_encryption

    monkeypatch.setenv("GLOSSARION_API_KEY_FERNET", Fernet.generate_key().decode("ascii"))
    handler = api_key_encryption.APIKeyEncryption()
    assert handler.key_file is None
    return sh.SecretBox(handler=handler, device="computer")


def _cloud(google, tmp_path, box, *, providers=None, own_client=False):
    store = lc.LibraryCloudStore(str(tmp_path / "cfg" / "library_cloud.json"), secrets=box)
    endpoints = {"auth_url": google.base + "/auth", "token_url": google.base + "/token",
                 "revoke_url": google.base + "/revoke", "api_base": google.base + "/drive/v3",
                 "upload_base": google.base + "/upload/drive/v3"}
    if own_client:
        store.set_own_client(use_own=True, client_id="client-id", client_secret="client-secret")
    lines = []
    cloud = lc.LibraryCloud(store, endpoints=endpoints, providers=providers, log_line=lines.append,
                            on_change=ui._emit_changed)
    return cloud, store, lines


def _pump(app, until=None, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents(QEventLoop.AllEvents, 50)
        if until is not None and until():
            return True
        time.sleep(0.01)
    return until is None


def _book(tmp_path, compiled=True):
    folder = tmp_path / "_isolated" / "Output" / "The Book"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "translation_progress.json").write_text("{}", encoding="utf-8")
    book = {"path": str(folder), "output_folder": str(folder), "name": "The Book", "type": "in_progress"}
    if compiled:
        epub = folder / "The Book.epub"
        epub.write_bytes(b"compiled epub bytes")
        book["output_epub_path"] = str(epub)
    return book


# ---------------------------------------------------------------------------------------------------
# Library settings
# ---------------------------------------------------------------------------------------------------


def test_settings_start_signed_out_with_sign_in_ready_and_save_the_drive_options(qapp, google, tmp_path, box,
                                                                                 monkeypatch):
    """Owner 2026-11-17: "just like mobile, there should be no oauth client and secret id fields": the window
    has Sign in with Google and nothing to set up; the sign-in uses the app's own Desktop client."""
    from PySide6.QtWidgets import QCheckBox, QLabel, QLineEdit

    import google_drive_core as gdc

    monkeypatch.setattr(gdc, "BUILTIN_DESKTOP_CLIENT_ID", "built-in.apps.googleusercontent.com")
    monkeypatch.setattr(gdc, "BUILTIN_DESKTOP_CLIENT_SECRET", "built-in-secret")
    cloud, store, _ = _cloud(google, tmp_path, box)
    dialog = ui.LibrarySettingsDialog(None, cloud=cloud)
    try:
        # off by default; Sign in is ready with nothing typed, and no reason line
        assert not dialog.drive_enabled.isChecked()
        assert dialog.mode.currentData() == "compiled" and dialog.folder.text() == "Glossarion"
        assert [dialog.mode.itemText(i) for i in range(dialog.mode.count())] == [dsc.MODE_LABELS[m]
                                                                                 for m in dsc.MODES]
        assert dialog.sign_in_button.isEnabled() and dialog.sign_in_button.text() == "Sign in with Google"
        assert dialog.sign_in_reason.isHidden() and dialog.sign_in_reason.text() == ""
        assert dsc.FOLDER_NOTE in [w.text() for w in dialog.findChildren(type(dialog.sign_in_reason))]
        # no OAuth client option or fields anywhere in the window
        assert not any(hasattr(dialog, name) for name in ("own_client", "client_id", "client_secret"))
        texts = [w.text() for w in dialog.findChildren(QLabel)] + [w.text() for w in dialog.findChildren(QCheckBox)]
        assert not any("OAuth" in text or "Client ID" in text or "Client secret" in text for text in texts)
        assert [w for w in dialog.findChildren(QLineEdit) if w.echoMode() == QLineEdit.Password] == [
            dialog.pixeldrain_key]
        # the house dropdown: Halgakos arrow, wheel ignored
        assert "Halgakos.ico" in dialog.mode.styleSheet()
        dialog.drive_enabled.setChecked(True)
        dialog.folder.setText(" Books / Glossarion ")
        assert not dialog.one_zip.isEnabled() and not dialog.one_zip.isChecked()   # the compiled file is one file
        dialog.mode.setCurrentIndex(dialog.mode.findData("full_raw"))
        assert dialog.one_zip.isEnabled()
        dialog.one_zip.setChecked(True)
        assert dialog.save()
        settings = store.drive_settings()
        assert (settings.enabled, settings.mode, settings.folder, settings.signed_in) == (
            True, "full_raw", "Books/Glossarion", False)
        assert store.own_client() == {"use_own": False, "client_id": "", "has_secret": False}
        assert dialog.save_button.text() == "💾 Saved!"
        assert "built-in-secret" not in Path(store.path).read_text("utf-8")  # the app's client is not stored
        assert google.requests == []
    finally:
        dialog.close()


def test_the_shipped_build_offers_sign_in_with_nothing_to_set_up(qapp, google, tmp_path, box, monkeypatch):
    import google_drive_core as gdc
    from test_cloud_drive_core import SHIPPED_DESKTOP_CLIENT

    assert all(SHIPPED_DESKTOP_CLIENT)  # this build has its own Google client
    monkeypatch.setattr(gdc, "BUILTIN_DESKTOP_CLIENT_ID", SHIPPED_DESKTOP_CLIENT[0])
    monkeypatch.setattr(gdc, "BUILTIN_DESKTOP_CLIENT_SECRET", SHIPPED_DESKTOP_CLIENT[1])
    cloud, store, _ = _cloud(google, tmp_path, box)
    dialog = ui.LibrarySettingsDialog(None, cloud=cloud)
    try:
        assert cloud.sign_in_status() == (True, "")
        assert dialog.sign_in_button.isEnabled() and dialog.sign_in_reason.isHidden()
        assert google.requests == []  # nothing is sent until Sign in is clicked
    finally:
        dialog.close()


def test_a_build_without_a_google_client_says_so(qapp, google, tmp_path, box, monkeypatch):
    import google_drive_core as gdc

    cloud, store, _ = _cloud(google, tmp_path, box)
    dialog = ui.LibrarySettingsDialog(None, cloud=cloud)
    try:
        assert not dialog.sign_in_button.isEnabled()
        assert dialog.sign_in_reason.text() == gdc.NO_DESKTOP_CLIENT
        assert "OAuth" not in gdc.NO_DESKTOP_CLIENT and "client" not in gdc.NO_DESKTOP_CLIENT.lower()
    finally:
        dialog.close()


def test_turning_a_site_on_asks_for_consent_first(qapp, google, tmp_path, box, monkeypatch):
    cloud, store, _ = _cloud(google, tmp_path, box)
    dialog = ui.LibrarySettingsDialog(None, cloud=cloud)
    shown = []

    def fake_exec(consent_dialog):
        shown.append((consent_dialog.windowTitle(), consent_dialog.confirm.isEnabled()))
        consent_dialog.checkbox.setChecked(True)
        assert consent_dialog.confirm.isEnabled()
        return answers.pop(0)

    answers = [QDialog.Rejected, QDialog.Accepted]
    monkeypatch.setattr(ui.ConsentDialog, "exec", fake_exec)
    try:
        box_ = dialog.provider_boxes["gofile"]
        box_.click()  # declined
        assert not store.provider_state("gofile").enabled and not box_.isChecked()
        box_.click()  # accepted
        state = store.provider_state("gofile")
        assert state.enabled and state.consented and box_.isChecked()
        assert dialog.provider_reasons["gofile"].text() == "Ready"
        assert shown == [("Share file via link · Gofile", False)] * 2
        # off and on again: no second consent
        box_.click()
        box_.click()
        assert store.provider_state("gofile").enabled and len(shown) == 2
        # pixeldrain needs the user's key
        answers.append(QDialog.Accepted)
        dialog.provider_boxes["pixeldrain"].click()
        assert dialog.provider_reasons["pixeldrain"].text() == "Add your pixeldrain API key"
        dialog.pixeldrain_key.setText("pd-key-value")
        assert dialog.save()
        assert store.pixeldrain_key() == "pd-key-value"
        assert dialog.provider_reasons["pixeldrain"].text() == "Ready"
        assert "pd-key-value" not in Path(store.path).read_text("utf-8")
    finally:
        dialog.close()


def _tick_overlay(checkbox):
    """The ✓ QLabel that _create_styled_checkbox paints over the indicator."""
    return next(label for label in checkbox.findChildren(ui.QLabel) if label.text() == "✓")


def test_a_declined_consent_leaves_no_tick_drawn_on_the_site(qapp, google, tmp_path, box, monkeypatch):
    """Owner: after Cancel in the consent window the site's box still showed its ✓ (refresh reset the box
    with its signals blocked, and the overlay follows stateChanged)."""
    cloud, store, _ = _cloud(google, tmp_path, box)
    dialog = ui.LibrarySettingsDialog(None, cloud=cloud)
    labels = []

    def decline(consent_dialog):
        labels.append(consent_dialog.confirm.text())
        return QDialog.Rejected

    monkeypatch.setattr(ui.ConsentDialog, "exec", decline)
    try:
        for provider_id in lc.DESKTOP_PROVIDERS:
            box_ = dialog.provider_boxes[provider_id]
            box_.click()
            qapp.processEvents()
            assert not box_.isChecked() and _tick_overlay(box_).isHidden(), provider_id
            assert not store.provider_state(provider_id).enabled
        # Library settings only turns a site on, so its button says so (never "Open transfer.it")
        assert labels == [ui.TURN_ON_LABEL] * len(lc.DESKTOP_PROVIDERS)
    finally:
        dialog.close()


def test_the_sites_are_listed_in_the_owners_order(qapp, google, tmp_path, box):
    # Google Drive first: a sync account, not a hosting site (owner, 2026-11-16)
    assert lc.DESKTOP_PROVIDERS == sh.PROVIDER_IDS == ("gdrive", "litterbox", "gofile", "send", "transferit",
                                                       "pixeldrain")
    cloud, store, _ = _cloud(google, tmp_path, box)
    for provider_id in lc.DESKTOP_PROVIDERS:
        store.set_provider_enabled(provider_id, True, consent=True)
    settings = ui.LibrarySettingsDialog(None, cloud=cloud)
    share = ui.ShareDialog(_book(tmp_path), None, cloud=cloud)
    try:
        assert list(settings.provider_boxes) == list(lc.DESKTOP_PROVIDERS)
        assert [settings.provider_boxes[p].text() for p in lc.DESKTOP_PROVIDERS] == [
            "Google Drive", "Litterbox", "Gofile", "Send (send.vis.ee)", "transfer.it", "pixeldrain"]
        assert [share.site_combo.itemData(i) for i in range(share.site_combo.count())] == list(lc.DESKTOP_PROVIDERS)
    finally:
        share.close()
        settings.close()


def test_litterbox_expiry_is_a_library_setting_defaulting_to_3_days(qapp, google, tmp_path, box):
    cloud, store, _ = _cloud(google, tmp_path, box)
    dialog = ui.LibrarySettingsDialog(None, cloud=cloud)
    try:
        combo = dialog.litterbox_time
        assert [combo.itemText(i) for i in range(combo.count())] == ["1 hour", "12 hours", "1 day", "3 days"]
        assert combo.currentData() == "72h" and store.litterbox_options() == {"time": "72h"}
        assert "Halgakos.ico" in combo.styleSheet()  # the house dropdown (style_combo)
        combo.setCurrentIndex(combo.findData("12h"))
        assert dialog.save()
        assert store.litterbox_options() == {"time": "12h"}
        assert store.set_litterbox_options(time="2d") == {"time": "72h"}  # not an API value
    finally:
        dialog.close()


def test_the_consent_button_looks_disabled_until_the_box_is_ticked(qapp, google, tmp_path, box):
    cloud, _store, _ = _cloud(google, tmp_path, box)
    dialog = ui.ConsentDialog(cloud.consent_text("litterbox"), confirm_label=ui.TURN_ON_LABEL)
    try:
        assert dialog.confirm.text() == "Turn on"
        assert ui.DISABLED_BUTTON_RULE.strip() in dialog.confirm.styleSheet()
        assert not dialog.confirm.isEnabled()
        dialog.checkbox.setChecked(True)
        assert dialog.confirm.isEnabled()
        dialog.checkbox.setChecked(False)
        assert not dialog.confirm.isEnabled()
    finally:
        dialog.close()
    text = " ".join(cloud.consent_text("transferit").lines)
    assert "You pick the file there and upload it yourself" in text and "you pick there" not in text
    plain = ui.ConsentDialog(cloud.consent_text("transferit"))
    try:
        assert plain.confirm.text() == "Open transfer.it"  # the text's own label when not overridden
    finally:
        plain.close()


def test_turning_google_drive_on_signs_in_in_the_browser(qapp, google, tmp_path, box, monkeypatch):
    cloud, store, _ = _cloud(google, tmp_path, box, own_client=True)
    opened, labels = [], []
    monkeypatch.setattr(ui.QDesktopServices, "openUrl", staticmethod(lambda url: opened.append(url.toString()) or True))

    def accept(consent_dialog):
        labels.append(consent_dialog.confirm.text())
        return QDialog.Accepted

    monkeypatch.setattr(ui.ConsentDialog, "exec", accept)
    dialog = ui.LibrarySettingsDialog(None, cloud=cloud)
    try:
        dialog.provider_boxes["gdrive"].click()
        assert labels == [ui.TURN_ON_AND_SIGN_IN_LABEL]
        assert store.provider_state("gdrive").enabled
        assert len(opened) == 1 and opened[0].startswith(google.base + "/auth")
        assert dialog.sign_in_button.text() == "Cancel sign-in"
        # another site: only turned on, nothing opened
        dialog.provider_boxes["transferit"].click()
        assert labels[-1] == ui.TURN_ON_LABEL and len(opened) == 1
        sign_in = dialog._sign_in
    finally:
        dialog.close()
    assert _pump(qapp, lambda: sign_in.session.closed, 10)


def test_open_in_browser_falls_back_and_says_so_when_nothing_opens(qapp, monkeypatch):
    import webbrowser

    calls, warnings = [], []
    monkeypatch.setattr(ui.QDesktopServices, "openUrl", staticmethod(lambda url: calls.append(("qt", url.toString()))
                                                                     or False))
    monkeypatch.setattr(webbrowser, "open", lambda url, *a, **k: calls.append(("py", url)) or True)
    monkeypatch.setattr(ui.QMessageBox, "warning", staticmethod(lambda *a, **k: warnings.append(a[2])))
    assert ui.open_in_browser("https://transfer.it/start") is True
    assert calls == [("qt", "https://transfer.it/start"), ("py", "https://transfer.it/start")] and not warnings
    monkeypatch.setattr(webbrowser, "open", lambda url, *a, **k: False)
    assert ui.open_in_browser("https://transfer.it/start") is False
    assert warnings and "https://transfer.it/start" in warnings[0]


def test_the_consent_text_is_the_shared_computer_wording(qapp, google, tmp_path, box):
    cloud, _store, _ = _cloud(google, tmp_path, box)
    consent = cloud.consent_text("gofile")
    dialog = ui.ConsentDialog(consent)
    labels = " ".join(label.text() for label in dialog.findChildren(ui.QLabel))
    assert "from this computer to Gofile" in labels and "mobile data" not in labels
    assert dialog.checkbox.text() == consent.checkbox and not dialog.confirm.isEnabled()
    dialog.close()


def test_sign_in_and_sign_out_from_the_settings_dialog(qapp, google, tmp_path, box, monkeypatch):
    cloud, store, lines = _cloud(google, tmp_path, box, own_client=True)
    opened = []

    def fake_open(url):
        opened.append(url.toString())
        threading.Thread(target=_browser, args=(google, url.toString()), daemon=True).start()
        return True

    monkeypatch.setattr(ui.QDesktopServices, "openUrl", staticmethod(fake_open))
    dialog = ui.LibrarySettingsDialog(None, cloud=cloud)
    try:
        assert dialog.sign_in_button.isEnabled() and not dialog.sign_out_button.isVisible()
        dialog.sign_in_button.click()
        assert opened and opened[0].startswith(google.base + "/auth")
        assert _pump(qapp, lambda: store.drive_settings().signed_in, 20)
        assert _pump(qapp, lambda: dialog._sign_in is None, 10)
        assert "Connected" in dialog.drive_state.text()
        assert store.refresh_token() == "refresh-from-code"
        monkeypatch.setattr(ui.QMessageBox, "question", staticmethod(lambda *a, **k: ui.QMessageBox.Yes))
        dialog.sign_out_button.click()
        assert _pump(qapp, lambda: not store.drive_settings().signed_in and dialog._task is None, 15)
        assert google.revoked == ["refresh-from-code"]
        assert "Not connected" in dialog.drive_state.text()
    finally:
        dialog.close()


def test_closing_the_settings_cancels_a_pending_browser_sign_in(qapp, google, tmp_path, box, monkeypatch):
    cloud, store, _ = _cloud(google, tmp_path, box, own_client=True)
    monkeypatch.setattr(ui.QDesktopServices, "openUrl", staticmethod(lambda url: True))  # the user never signs in
    dialog = ui.LibrarySettingsDialog(None, cloud=cloud)
    dialog.sign_in_button.click()
    assert dialog.sign_in_button.text() == "Cancel sign-in"
    sign_in = dialog._sign_in
    dialog.close()
    assert _pump(qapp, lambda: sign_in.session.closed, 10)
    assert not store.drive_settings().signed_in


# ---------------------------------------------------------------------------------------------------
# Share
# ---------------------------------------------------------------------------------------------------


def test_share_uploads_the_compiled_file_in_the_background_and_shows_the_link(qapp, google, tmp_path, box):
    import share_hosting_gofile as gf

    gofile = FakeGofile()
    try:
        provider = gf.GofileProvider(api_base=gofile.base, upload_url=gofile.base + "/uploadfile")
        cloud, store, lines = _cloud(google, tmp_path, box, providers={"gofile": provider})
        store.set_provider_enabled("gofile", True, consent=True)
        book = _book(tmp_path)
        dialog = ui.ShareDialog(book, None, cloud=cloud)
        try:
            assert dialog.file_combo.count() == 1 and dialog.file_combo.currentData() == book["output_epub_path"]
            assert dialog.site_combo.currentData() == "gofile" and dialog.upload_button.isEnabled()
            assert not dialog.no_site_row.isVisibleTo(dialog) and not dialog.compile_row.isVisibleTo(dialog)
            dialog.upload_button.click()
            assert dialog._upload is not None and not dialog.upload_button.isVisibleTo(dialog)
            assert _pump(qapp, lambda: dialog._upload is None, 15)
            assert dialog.link.text() == "https://gofile.io/d/AbC123" and dialog.link_row.isVisibleTo(dialog)
            assert b"compiled epub bytes" in gofile.bodies[0][2]
            # recorded under the book, listed in the dialog, Copy puts it on the clipboard
            records = cloud.links_for(ui.book_key(book))
            assert records and records[0]["url"] == "https://gofile.io/d/AbC123"
            assert any("Gofile" in label.text() for label in dialog.findChildren(ui.QLabel))
            dialog.copy_button.click()
            assert QApplication.clipboard().text() == "https://gofile.io/d/AbC123"
            assert any("Share link ready" in line for line in lines)
        finally:
            dialog.close()
    finally:
        gofile.close()


def test_books_on_the_library_shelf_never_share_their_links(qapp, google, tmp_path, box, monkeypatch):
    """Organized / imported books without an output folder: links are keyed by the book's own file."""
    shelf = tmp_path / "Library" / "Translated"
    shelf.mkdir(parents=True)
    books = []
    for name in ("Alpha", "Beta"):
        path = shelf / f"{name}.epub"
        path.write_bytes(name.encode())
        books.append({"path": str(path), "name": name, "type": "translated", "in_library": True})
    monkeypatch.setattr(ui, "_resolve_book_output_folder", lambda book: "")
    monkeypatch.setattr(ui, "_resolve_book_translated_file", lambda book: book["path"])
    alpha, beta = (ui.book_key(b) for b in books)
    assert alpha != beta and alpha == lc.book_key_for(books[0]["path"])
    assert lc.book_key_for(str(shelf)) not in (alpha, beta)
    cloud, store, _ = _cloud(google, tmp_path, box)
    store.add_link(alpha, books[0]["path"], "gofile", sh.UploadResult("https://gofile.io/d/A1"))
    assert cloud.links_for(beta) == [] and len(cloud.links_for(alpha)) == 1


def test_share_without_a_site_points_to_library_settings(qapp, google, tmp_path, box):
    cloud, store, _ = _cloud(google, tmp_path, box)
    opened = []
    dialog = ui.ShareDialog(_book(tmp_path), None, cloud=cloud, open_settings=lambda: opened.append(True))
    try:
        assert dialog.site_combo.count() == 0 and dialog.no_site_row.isVisibleTo(dialog)
        assert not dialog.upload_button.isEnabled()
        dialog.settings_button.click()
        assert opened == [True]
        # a site turned on in Library settings shows up at once
        store.set_provider_enabled("send", True, consent=True)
        ui._emit_changed("share")
        assert _pump(qapp, lambda: dialog.site_combo.count() == 1, 5)
        assert dialog.upload_button.isEnabled() and not dialog.no_site_row.isVisibleTo(dialog)
        # Google Drive as a share site needs the sign-in
        store.set_provider_enabled("gdrive", True, consent=True)
        ui._emit_changed("share")
        assert _pump(qapp, lambda: dialog.site_combo.count() == 2, 5)
        dialog.site_combo.setCurrentIndex(dialog.site_combo.findData("gdrive"))
        assert not dialog.upload_button.isEnabled() and "Sign in" in dialog.site_reason.text()
    finally:
        dialog.close()
    assert google.requests == []


def test_share_offers_the_librarys_compile_when_nothing_is_compiled(qapp, google, tmp_path, box):
    cloud, store, _ = _cloud(google, tmp_path, box)
    store.set_provider_enabled("send", True, consent=True)
    book = _book(tmp_path, compiled=False)
    compiled = []

    def compile_cb():
        compiled.append(True)

    dialog = ui.ShareDialog(book, None, cloud=cloud, compile_cb=compile_cb)
    try:
        assert dialog.file_combo.count() == 0 and dialog.compile_row.isVisibleTo(dialog)
        assert dialog.compile_button.isVisibleTo(dialog) and dialog.compile_button.text().endswith("Compile EPUB")
        assert not dialog.upload_button.isEnabled()
        dialog.compile_button.click()
        assert compiled == [True] and "Compiling" in dialog.compile_note.text()
        (Path(book["path"]) / "The Book.epub").write_bytes(b"new")  # the compile finished
        assert _pump(qapp, lambda: dialog.file_combo.count() == 1, 10)
        assert dialog.upload_button.isEnabled() and not dialog.compile_row.isVisibleTo(dialog)
    finally:
        dialog.close()


def test_transferit_handoff_in_the_share_dialog(qapp, google, tmp_path, box, monkeypatch):
    cloud, store, _ = _cloud(google, tmp_path, box)
    store.set_provider_enabled("transferit", True, consent=True)
    opened = []
    monkeypatch.setattr(ui.QDesktopServices, "openUrl", staticmethod(lambda url: opened.append(url.toString())))
    book = _book(tmp_path)
    dialog = ui.ShareDialog(book, None, cloud=cloud)
    try:
        assert dialog.upload_button.text() == "Open transfer.it"
        dialog.upload_button.click()
        assert opened == ["https://transfer.it/start"] and dialog.handoff.isVisibleTo(dialog)
        # a failure while preparing is shown on the window, never a silent click
        monkeypatch.setattr(cloud, "transferit_plan", lambda path: (_ for _ in ()).throw(RuntimeError("boom")))
        dialog.upload_button.click()
        assert dialog.status.text() == "⚠️ RuntimeError: boom" and opened == ["https://transfer.it/start"]
        assert "The Book.epub" in dialog.handoff_hint.text()
        dialog.paste.setText("https://transfer.it/t/AbCdEf12")
        dialog.save_link_button.click()
        assert dialog.link.text() == "https://transfer.it/t/AbCdEf12"
        assert cloud.links_for(ui.book_key(book))[0]["provider"] == "transferit"
    finally:
        dialog.close()


# ---------------------------------------------------------------------------------------------------
# epub_library wiring: header button, card menu, Book Details
# ---------------------------------------------------------------------------------------------------


def _library(qapp):
    dialog = epub_library.EpubLibraryDialog(config={"epub_library_tab": 0})
    dialog._initial_scan_started = True
    dialog._auto_refresh = lambda: None
    dialog.show()
    dialog._auto_refresh_timer.stop()
    dialog._hide_loading()
    qapp.processEvents()
    return dialog


def _menu_actions(library, book, monkeypatch):
    captured = {}

    class GrabMenu(QMenu):
        def exec(self, *args, **kwargs):  # noqa: A003 - QMenu.exec
            captured["menu"] = self
            captured["texts"] = [a.text() for a in self.actions()]

    monkeypatch.setattr(epub_library, "QMenu", GrabMenu)
    library._show_context_menu(book, QPoint(5, 5))
    return captured


def test_library_header_has_the_settings_button(qapp, google, tmp_path, box, monkeypatch):
    cloud, _store, _ = _cloud(google, tmp_path, box)
    monkeypatch.setattr(lc, "_INSTANCE", cloud)
    opened = []
    monkeypatch.setattr(ui, "open_library_settings", lambda parent=None: opened.append(parent))
    library = _library(qapp)
    try:
        button = library._library_settings_btn
        assert "Settings" in button.text() and "Google Drive" in button.toolTip()
        button.click()
        assert opened == [library]
    finally:
        library.close()


def test_card_menu_offers_share_and_sync_to_drive_only_when_sync_is_on(qapp, google, tmp_path, box,
                                                                       monkeypatch):
    cloud, store, _ = _cloud(google, tmp_path, box, own_client=True)
    monkeypatch.setattr(lc, "_INSTANCE", cloud)
    book = _book(tmp_path)
    library = _library(qapp)
    try:
        texts = _menu_actions(library, book, monkeypatch)["texts"]
        assert "\U0001f4e4  Share…" in texts and "☁️  Sync to Drive now" not in texts
        store.save_refresh_token("refresh-1")
        assert "☁️  Sync to Drive now" not in _menu_actions(library, book, monkeypatch)["texts"]
        store.set_drive_options(enabled=True)
        captured = _menu_actions(library, book, monkeypatch)
        assert "☁️  Sync to Drive now" in captured["texts"]
        # Share opens the Share dialog with the Library's own compile
        shared = []
        monkeypatch.setattr(ui, "open_share_dialog",
                            lambda parent, b, compile_cb=None: shared.append((parent, b, compile_cb)))
        action = [a for a in captured["menu"].actions() if a.text().startswith("\U0001f4e4")][0]
        action.trigger()
        assert shared and shared[0][0] is library and shared[0][1] is book and callable(shared[0][2])
        # Sync to Drive now queues the book (full mode: the whole folder) and uploads it
        store.set_drive_options(mode="full")
        monkeypatch.setattr(ui.QToolTip, "showText", staticmethod(lambda *a, **k: None))
        action = [a for a in captured["menu"].actions() if "Sync to Drive now" in a.text()][0]
        action.trigger()
        assert cloud.sync.worker.wait_idle(15)
        tree = google.tree()
        assert tree.get("Glossarion/The Book/The Book/The Book.epub") == b"compiled epub bytes"
        assert tree.get("Glossarion/The Book/The Book/translation_progress.json") == b"{}"
    finally:
        library.close()


def test_book_details_has_a_share_button(qapp, google, tmp_path, box, monkeypatch):
    cloud, _store, _ = _cloud(google, tmp_path, box)
    monkeypatch.setattr(lc, "_INSTANCE", cloud)
    monkeypatch.setattr(epub_library.BookDetailsDialog, "_start_loading", lambda self: None)
    shared = []
    monkeypatch.setattr(ui, "open_share_dialog",
                        lambda parent, b, compile_cb=None: shared.append((parent, b, compile_cb)))
    book = _book(tmp_path, compiled=False)
    details = epub_library.BookDetailsDialog(dict(book), config={})
    try:
        details._auto_refresh_timer.stop()
        assert "Share" in details._share_btn.text()
        details._share_btn.click()
        assert shared and shared[0][0] is details
        assert shared[0][2] == details._on_compile_epub_clicked
    finally:
        details.close()


# ---------------------------------------------------------------------------------------------------
# the compile hooks: the Library / main-window compile and the end of a translation run
# ---------------------------------------------------------------------------------------------------


class _Owner:
    def __init__(self):
        self.lines = []

    def append_log(self, line):
        self.lines.append(line)


def _compile_paths(monkeypatch):
    """(Library compile hook, translation-run hook) as the app calls them."""
    import translator_gui
    import TransateKRtoEN

    monkeypatch.setattr(translator_gui.QTimer, "singleShot", staticmethod(lambda *a, **k: None))  # no boxes
    owner = _Owner()

    def library_compile(path):
        translator_gui.TranslatorGUI._notify_compile_result(owner, "epub", path=path)

    def translation_run(path):
        TransateKRtoEN._report_compiled_output("epub", path)

    return owner, library_compile, translation_run


def test_both_compile_paths_upload_when_sync_is_on(qapp, google, tmp_path, box, monkeypatch):
    import translator_gui

    cloud, store, lines = _cloud(google, tmp_path, box, own_client=True)
    monkeypatch.setattr(lc, "_INSTANCE", cloud)
    owner, library_compile, translation_run = _compile_paths(monkeypatch)
    translator_gui.TranslatorGUI._install_library_cloud_hook(owner)  # what TranslatorGUI.__init__ does
    assert cloud.log_line == owner.append_log
    store.save_refresh_token("refresh-1")
    store.set_drive_options(enabled=True)
    book = _book(tmp_path)
    epub = book["output_epub_path"]
    library_compile(epub)
    assert cloud.sync.worker.wait_idle(15)
    assert google.tree() == {"Glossarion/": b"", "Glossarion/The Book.epub": b"compiled epub bytes"}
    Path(epub).write_bytes(b"recompiled at the end of a translation run")
    translation_run(epub)
    assert cloud.sync.worker.wait_idle(15)
    # the same Drive file, updated in place
    assert google.tree() == {"Glossarion/": b"",
                             "Glossarion/The Book.epub": b"recompiled at the end of a translation run"}
    assert store.last_sync()["updated"] == 1
    assert any("Drive sync done" in line for line in owner.lines)
    # a failed compile and a non-book file send nothing
    before = len(google.requests)
    translator_gui.TranslatorGUI._notify_compile_result(owner, "epub", error="boom")
    translation_run(str(Path(book["path"]) / "translation_progress.json"))
    assert cloud.sync.worker.wait_idle(5) and len(google.requests) == before


def test_sync_is_off_by_default_and_both_compile_paths_send_nothing(qapp, google, tmp_path, box, monkeypatch):
    import translator_gui

    cloud, store, lines = _cloud(google, tmp_path, box, own_client=True)
    monkeypatch.setattr(lc, "_INSTANCE", cloud)
    owner, library_compile, translation_run = _compile_paths(monkeypatch)
    translator_gui.TranslatorGUI._install_library_cloud_hook(owner)
    epub = _book(tmp_path)["output_epub_path"]
    library_compile(epub)
    translation_run(epub)
    store.save_refresh_token("refresh-1")  # signed in, switch still off
    library_compile(epub)
    translation_run(epub)
    assert cloud.sync.worker.wait_idle(5)
    assert google.requests == [] and owner.lines == [] and store.last_sync() is None
    assert not Path(store.path).exists() or '"enabled": false' in Path(store.path).read_text("utf-8")


def test_the_translation_engine_reports_each_end_of_run_compile():
    """Both EPUB builds (text and image mode) and the PDF output of a translation run report the file."""
    source = (SRC / "TransateKRtoEN.py").read_text(encoding="utf-8")
    assert source.count('_report_compiled_output("epub", compiled_epub)') == 2
    # the multi-section PDF and the single-section shortcut
    assert source.count('_report_compiled_output("pdf", combined_path)') == 2
    gui = (SRC / "translator_gui.py").read_text(encoding="utf-8")
    assert "self._install_library_cloud_hook()" in gui and "library_cloud.reset_instance()" in gui


def test_new_desktop_ui_module_follows_the_epub_library_spec_tiers():
    """library_cloud_ui is Qt + epub_library: in exactly the specs that ship epub_library."""
    import ast

    for spec_path in sorted(SRC.glob("translator*.spec")):
        source = spec_path.read_text(encoding="utf-8")

        def names(block):
            lines = source.splitlines()
            start = next(i for i, line in enumerate(lines) if line.startswith(f"{block} = ["))
            end = next(j for j in range(start + 1, len(lines)) if lines[j].rstrip() == "]")
            values = ast.literal_eval("\n".join(lines[start:end + 1]).split("=", 1)[1].strip())
            return [Path(v[0]).stem if isinstance(v, tuple) else v for v in values]

        for block in ("app_files", "app_modules"):
            listed = names(block)
            assert listed.count("library_cloud_ui") == listed.count("epub_library"), (spec_path.name, block)
    data = (SRC / "library_cloud_ui.py").read_bytes()
    ast.parse(data.decode("utf-8"), feature_version=(3, 10))
    assert data.count(b"\r\n") in (0, data.count(b"\n"))


# ---------------------------------------------------------------------------------------------------
# closing a shown dialog
# ---------------------------------------------------------------------------------------------------


def _shown(dialog, app):
    """Show ``dialog`` without putting it on the screen: a shown QDialog turns a close event into reject()."""
    from PySide6.QtCore import Qt

    dialog.setAttribute(Qt.WA_DontShowOnScreen, True)
    dialog.show()
    app.processEvents()
    assert dialog.isVisible()
    return dialog


def _close_it(dialog, how):
    from PySide6.QtWidgets import QPushButton

    if how == "button":
        buttons = [b for b in dialog.findChildren(QPushButton) if b.text() == "Close"]
        assert len(buttons) == 1
        buttons[0].click()
    elif how == "escape":
        dialog.reject()
    else:  # the window's X
        dialog.close()


@pytest.mark.parametrize("how", ["button", "escape", "window"])
def test_a_shown_library_settings_dialog_closes(qapp, google, tmp_path, box, how):
    cloud, _store, _lines = _cloud(google, tmp_path, box)
    dialog = _shown(ui.LibrarySettingsDialog(None, cloud=cloud), qapp)
    _close_it(dialog, how)
    qapp.processEvents()
    assert not dialog.isVisible()
    assert dialog._released
    ui._emit_changed("drive")  # a closed dialog no longer listens
    qapp.processEvents()


@pytest.mark.parametrize("how", ["button", "escape", "window"])
def test_a_shown_share_dialog_closes(qapp, google, tmp_path, box, how):
    cloud, _store, _lines = _cloud(google, tmp_path, box)
    dialog = _shown(ui.ShareDialog(_book(tmp_path), None, cloud=cloud), qapp)
    _close_it(dialog, how)
    qapp.processEvents()
    assert not dialog.isVisible()
    assert dialog._released and not dialog._poll.isActive()


def test_no_library_dialog_calls_close_from_reject():
    """reject() -> close() -> closeEvent() -> reject() made Qt refuse the close: the window stayed open."""
    import ast

    tree = ast.parse((SRC / "library_cloud_ui.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "reject":
            calls = [n.func.attr for n in ast.walk(node)
                     if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
            assert "close" not in calls, node.lineno
