"""Image order widgets shared by the manga Files list and the image ZIP order dialog.

The manga translator's "Sort:" bar (↑ Name / ↑ Number / ↑ Date / ⇅ Reverse) and its
drag-and-drop file list are built here; MangaTranslationTab builds its Files list
with them, and the image-only ZIP order dialog (shown the first time Run Translation
starts on such a ZIP) offers the same controls. The confirmed order is saved as
``<book>.content.opf`` beside the generated EPUB (image_archive_epub), which the
conversion, the run and the Progress Manager follow.
"""

import os

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QDialog, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
    QMenu, QMessageBox, QPushButton, QVBoxLayout, QWidget,
)

from image_sort_core import (
    INITIAL_SORT_ASCENDING, MOVE_ACTIONS, move_destination, move_item, sort_button_text, sort_paths,
)

#: Style of the manga Files list's sort buttons.
SORT_BUTTON_STYLE = (
    "QPushButton { background-color: #6c757d; color: white; padding: 4px 8px; font-size: 9pt; } "
    "QPushButton:hover { background-color: #5a6268; }"
)

#: Style of the manga Files list (dark rows, blue selection, dashed border while dropping files).
ORDER_LIST_STYLE = (
    "QListWidget { background-color: #17191c; color: #d8dee7; "
    "border: 1px solid #3a4149; border-radius: 4px; outline: none; }"
    "QListWidget[mangaDropActive=\"true\"] { background-color: #1b2730; "
    "border: 2px dashed #62c8ff; }"
    "QListWidget::item { background-color: #23262a; color: #d8dee7; "
    "padding: 1px 8px; border-left: 4px solid transparent; "
    "border-bottom: 1px solid #17191c; }"
    "QListWidget::item:hover:!selected { background-color: #30363d; color: #ffffff; }"
    "QListWidget::item:selected { background-color: #175f86; color: #ffffff; "
    "border-left: 4px solid #62c8ff; font-weight: bold; }"
    "QListWidget::item:selected:!active { background-color: #175f86; color: #ffffff; "
    "border-left: 4px solid #62c8ff; }"
)


def build_sort_bar(on_toggle, on_reverse):
    """The manga Files list's "Sort:" row.

    ``on_toggle(sort_type)`` runs for Name / Number / Date ('name', 'numeric',
    'date'), ``on_reverse()`` for ⇅ Reverse. Returns ``(frame, buttons)`` with
    ``buttons`` keyed 'name', 'numeric', 'date' and 'reverse'.
    """
    frame = QWidget()
    layout = QHBoxLayout(frame)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(4)

    sort_label = QLabel("Sort:")
    sort_label.setStyleSheet("color: #e0e0e0; font-weight: bold;")
    layout.addWidget(sort_label)

    buttons = {}
    for sort_type, text, tooltip in (
        ('name', "↑ Name", "Sort by filename (A-Z). Click again to reverse."),
        ('numeric', "↑ Number", "Sorted numerically (1, 2, 10). Click to reverse."),
        ('date', "↑ Date", "Sort by file date (oldest first). Click again to reverse."),
    ):
        btn = QPushButton(text)
        btn.setToolTip(tooltip)
        btn.clicked.connect(lambda _checked=False, s=sort_type: on_toggle(s))
        btn.setStyleSheet(SORT_BUTTON_STYLE)
        layout.addWidget(btn)
        buttons[sort_type] = btn

    reverse_btn = QPushButton("⇅ Reverse")
    reverse_btn.setToolTip("Reverse current order")
    reverse_btn.clicked.connect(lambda _checked=False: on_reverse())
    reverse_btn.setStyleSheet(SORT_BUTTON_STYLE)
    layout.addWidget(reverse_btn)
    buttons['reverse'] = reverse_btn

    layout.addStretch()
    return frame, buttons


def configure_order_list(listbox):
    """Give a QListWidget the manga Files list's look and drag-and-drop reordering."""
    listbox.setSelectionMode(QListWidget.ExtendedSelection)
    listbox.setStyleSheet(ORDER_LIST_STYLE)
    listbox.setDragDropMode(QListWidget.InternalMove)
    listbox.setDefaultDropAction(Qt.MoveAction)
    listbox.setAcceptDrops(True)
    listbox.viewport().setAcceptDrops(True)
    return listbox


def add_move_actions(menu, row, count, on_move, enabled=True):
    """The manga Files list's right-click moves (Move Up One / Down One / to Top / to Bottom).

    ``on_move(direction)`` runs with 'up', 'down', 'top' or 'bottom'; an action that
    would not move the row at *row* (of *count*) is disabled.
    """
    actions = {}
    for direction, text in MOVE_ACTIONS:
        action = menu.addAction(text)
        action.setEnabled(bool(enabled) and move_destination(row, count, direction) is not None)
        action.triggered.connect(lambda _checked=False, d=direction: on_move(d))
        actions[direction] = action
    return actions


def apply_sort_button_text(buttons, sort_type, ascending):
    """Show the direction a sort button just applied (manga ``_toggle_sort``)."""
    btn = (buttons or {}).get(sort_type)
    if btn is None:
        return
    text, tooltip = sort_button_text(sort_type, ascending)
    btn.setText(text)
    btn.setToolTip(tooltip)


class ImageOrderDialog(QDialog):
    """Review / change the reading order of an image-only ZIP before OCR starts."""

    def __init__(self, parent, archive_path, names, dates=None, sort_label="numeric"):
        super().__init__(parent)
        self.archive_path = archive_path
        self._dates = dict(dates or {})
        folders = {os.path.dirname(str(name).replace("\\", "/")) for name in names}
        # Pages of an archive with several folders are shown as folder/name; each
        # folder stays one chapter of the book (image_archive_epub groups by folder).
        self._multi_folder = len(folders) > 1
        self.sort_label = sort_label or "numeric"
        self._sort_ascending = dict(INITIAL_SORT_ASCENDING)
        self.setWindowTitle("Image Order")
        self.setObjectName("ImageOrderDialog")
        self.setStyleSheet("QDialog#ImageOrderDialog { background-color: #1e1e1e; color: white; }"
                           " QLabel { color: #e0e0e0; }")
        self.resize(560, 640)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        title = QLabel(f"<b>{os.path.basename(str(archive_path or ''))}</b> — {len(names)} image(s)")
        title.setTextFormat(Qt.RichText)
        layout.addWidget(title)
        hint = QLabel(
            "Check the reading order before OCR starts. Sort, or drag images to move them. "
            "The order is saved as a .content.opf file next to the book's EPUB and used for "
            "OCR, translation and the Progress Manager."
            + (" Right-click an image to move it up, down, to the top or to the bottom." )
            + (" Each folder stays one chapter: pages moved into another folder's run are"
               " kept with their own folder." if self._multi_folder else "")
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #b8c7d9; font-size: 9pt;")
        layout.addWidget(hint)

        sort_frame, self.sort_buttons = build_sort_bar(self._toggle_sort, self._reverse)
        layout.addWidget(sort_frame)

        self.listbox = configure_order_list(QListWidget())
        self.listbox.setMinimumHeight(360)
        layout.addWidget(self.listbox, 1)
        self._fill(names)
        self.listbox.model().rowsMoved.connect(self._on_rows_moved)
        self.listbox.setContextMenuPolicy(Qt.CustomContextMenu)
        self.listbox.customContextMenuRequested.connect(self._show_context_menu)

        self.count_label = QLabel("")
        self.count_label.setStyleSheet("color: #9fb7d5; font-size: 8pt;")
        layout.addWidget(self.count_label)
        self._update_count_label()

        buttons = QHBoxLayout()
        buttons.addStretch()
        self.confirm_btn = QPushButton("✅ Confirm Order")
        self.confirm_btn.setDefault(True)
        self.confirm_btn.setStyleSheet(
            "QPushButton { background-color: #28a745; color: white; padding: 6px 14px; font-weight: bold; }"
            "QPushButton:hover { background-color: #218838; }")
        self.confirm_btn.clicked.connect(self.accept)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setStyleSheet(
            "QPushButton { background-color: #6c757d; color: white; padding: 6px 14px; }"
            "QPushButton:hover { background-color: #5a6268; }")
        self.cancel_btn.clicked.connect(self.reject)
        buttons.addWidget(self.confirm_btn)
        buttons.addWidget(self.cancel_btn)
        layout.addLayout(buttons)

    # -- list ----------------------------------------------------------------
    def _fill(self, names):
        self.listbox.clear()
        for index, name in enumerate(names, 1):
            text = str(name).replace("\\", "/") if self._multi_folder else os.path.basename(str(name))
            item = QListWidgetItem(text)
            item.setData(Qt.UserRole, name)
            item.setToolTip(str(name))
            self.listbox.addItem(item)

    def ordered_names(self):
        return [self.listbox.item(i).data(Qt.UserRole) for i in range(self.listbox.count())]

    def _update_count_label(self):
        labels = {'numeric': "numerical", 'name': "by name", 'date': "by date", 'custom': "custom"}
        self.count_label.setText(
            f"{self.listbox.count()} image(s), order: {labels.get(self.sort_label, self.sort_label)}")

    def _on_rows_moved(self, *_args):
        self.sort_label = "custom"
        self._update_count_label()

    def _show_context_menu(self, position):
        item = self.listbox.itemAt(position)
        if item is None:
            return
        row = self.listbox.row(item)
        menu = QMenu(self)
        menu.setStyleSheet("QMenu::item { padding: 4px 16px; }")
        add_move_actions(menu, row, self.listbox.count(), lambda d, r=row: self.move_row(r, d))
        menu.exec(self.listbox.mapToGlobal(position))

    def move_row(self, row, direction):
        """Move the image at *row* ('up', 'down', 'top', 'bottom'); True when it moved."""
        moved = move_item(self.ordered_names(), row, direction)
        if moved is None:
            return False
        names, destination = moved
        self._fill(names)
        self.listbox.setCurrentRow(destination)
        self.listbox.scrollToItem(self.listbox.item(destination), QAbstractItemView.PositionAtCenter)
        self.sort_label = "custom"
        self._update_count_label()
        return True

    # -- sorting (the manga Files list's buttons) -----------------------------
    def _toggle_sort(self, sort_type):
        ascending = self._sort_ascending.get(sort_type, True)
        self._apply(sort_paths(
            self.ordered_names(), sort_type, reverse=not ascending,
            # The full member path: pages of one folder stay together (folder, then file)
            name_of=lambda name: str(name).replace("\\", "/"),
            mtime_of=lambda name: self._dates.get(name, 0),
        ))
        self._sort_ascending[sort_type] = not ascending
        apply_sort_button_text(self.sort_buttons, sort_type, ascending)
        self.sort_label = sort_type if ascending else "custom"
        self._update_count_label()

    def _reverse(self):
        self._apply(sort_paths(self.ordered_names(), 'reverse'))
        self.sort_label = "custom"
        self._update_count_label()

    def _apply(self, names):
        current = self.listbox.currentItem()
        current_name = current.data(Qt.UserRole) if current is not None else None
        self._fill(names)
        if current_name is not None:
            for i in range(self.listbox.count()):
                if self.listbox.item(i).data(Qt.UserRole) == current_name:
                    self.listbox.setCurrentRow(i)
                    self.listbox.scrollToItem(self.listbox.item(i), QAbstractItemView.PositionAtCenter)
                    break


def _image_zip_candidates(files, conversion_dir=""):
    """(archive, sidecar) for every selected image-only ZIP/CBZ without a saved order."""
    try:
        from image_archive_epub import (
            image_order_epub_path, image_order_sidecar_path, is_epub_zip, scan_image_archive,
        )
    except Exception:
        return []
    out = []
    for path in files or []:
        path = str(path or "")
        if not path.lower().endswith((".zip", ".cbz")) or not os.path.isfile(path):
            continue
        sidecar = image_order_sidecar_path(image_order_epub_path(path, conversion_dir))
        if os.path.isfile(sidecar):
            continue
        try:
            if is_epub_zip(path):
                continue
            scan = scan_image_archive(path)
        except Exception:
            continue
        if scan.image_count and (scan.is_image_archive or scan.nested_archive_count):
            out.append((path, sidecar))
    return out


def confirm_image_zip_orders(parent, files, conversion_dir=""):
    """Ask for the reading order of each new image-only ZIP; False when cancelled.

    Called by Run Translation before the run starts. Archives that already have a
    ``.content.opf`` order file are not asked again.
    """
    from image_archive_epub import archive_image_dates, archive_image_names, write_image_order

    for archive_path, sidecar in _image_zip_candidates(files, conversion_dir):
        names = archive_image_names(archive_path)
        if not names:
            continue
        dialog = ImageOrderDialog(parent, archive_path, names, archive_image_dates(archive_path))
        try:
            if dialog.exec() != QDialog.Accepted:
                return False
            write_image_order(sidecar, archive_path, dialog.ordered_names(), sort_label=dialog.sort_label)
        finally:
            dialog.deleteLater()
    return True


def reopen_image_order(parent, epub_path, output_dir="", reset_progress=None):
    """Progress Manager › Image Order: change a converted book's order and rebuild its EPUB.

    Saved OCR text, the extracted images and translated chapters are keyed by page
    position, so a new order would give old pages' text to other pages. When the
    book's output folder holds any of them the user is asked first; on Yes they are
    cleared (``clear_image_order_outputs``) and ``reset_progress()`` resets the
    book's chapters for retranslation. Returns True when a new order was saved.
    """
    from image_archive_epub import (
        archive_image_dates, clear_image_order_outputs, convert_image_archive_to_epub,
        image_order_outputs_exist, image_order_sidecar_path, read_image_order,
        scan_image_archive, write_image_order,
    )

    sidecar = image_order_sidecar_path(epub_path)
    doc = read_image_order(sidecar) or {}
    archive_path = doc.get("archive") or ""
    if not archive_path or not os.path.isfile(archive_path):
        QMessageBox.warning(
            parent, "Image Order",
            "The source ZIP of this book was not found, so its image order cannot be changed.\n\n"
            f"{archive_path or os.path.basename(epub_path)}")
        return False
    dialog = ImageOrderDialog(parent, archive_path, doc.get("order") or [],
                              archive_image_dates(archive_path), sort_label=doc.get("sort") or "custom")
    try:
        if dialog.exec() != QDialog.Accepted:
            return False
        order = dialog.ordered_names()
        sort_label = dialog.sort_label
    finally:
        dialog.deleteLater()
    if order == doc.get("order"):
        return False
    if output_dir and image_order_outputs_exist(output_dir):
        reply = QMessageBox.question(
            parent, "Image Order",
            "OCR text and translations are saved by page position, so the new order "
            "would give each page another page's text.\n\n"
            "This book's OCR text, extracted images and translated chapters will be "
            "cleared and redone on the next run. Continue?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if reply != QMessageBox.Yes:
            return False
    write_image_order(sidecar, archive_path, order, sort_label=sort_label)
    scan = scan_image_archive(archive_path)
    convert_image_archive_to_epub(
        archive_path, epub_path,
        allow_unsupported=bool(scan.image_count and scan.nested_archive_count),
    )
    if output_dir:
        clear_image_order_outputs(output_dir)
        if callable(reset_progress):
            reset_progress()
    return True


def image_order_available(epub_path):
    """True for an EPUB generated from an image-only ZIP whose order file names its source."""
    try:
        from image_archive_epub import image_order_sidecar_path, read_image_order
        doc = read_image_order(image_order_sidecar_path(epub_path))
        return bool(doc and doc.get("archive"))
    except Exception:
        return False
