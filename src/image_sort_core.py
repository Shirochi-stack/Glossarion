"""Image ordering shared by the manga Files list and the image ZIP order dialog.

GUI-free (imported by lite builds through image_archive_epub). The manga
translator's sort buttons (Name / Number / Date / Reverse) and the image-only
ZIP order dialog call the same functions, so both lists sort identically.
"""

import os
import re

#: Sort types offered by the sort buttons, in button order.
SORT_TYPES = ("name", "numeric", "date")

#: Direction state of the sort buttons when a list is first shown. Number starts
#: sorted ascending (the default order), so its next click reverses the order.
INITIAL_SORT_ASCENDING = {"name": True, "numeric": False, "date": True}


def natural_sort_key(text):
    """Generate a key for natural/numerical sorting.
    Converts numeric portions to integers for proper ordering.
    Examples: '1.png', '2.png', '10.png' -> sorted correctly as 1, 2, 10
    """
    def convert(part):
        return (0, int(part)) if part.isdigit() else (1, part.lower())
    return [convert(c) for c in re.split('([0-9]+)', str(text))]


def sort_paths(paths, sort_type, reverse=False, name_of=None, mtime_of=None):
    """Return *paths* sorted like the manga sort buttons.

    ``sort_type`` is 'name' (case-insensitive filename), 'numeric' (natural sort of
    the filename), 'date' (modification time) or 'reverse' (current order
    reversed). ``name_of`` maps an item to the name it is sorted by (default: the
    basename) and ``mtime_of`` to its date (default: os.path.getmtime, 0 when the
    file is gone). Unknown sort types return the order unchanged.
    """
    items = list(paths or [])
    if name_of is None:
        name_of = os.path.basename
    if mtime_of is None:
        def mtime_of(path):
            return os.path.getmtime(path) if os.path.exists(path) else 0
    if sort_type == 'reverse':
        items.reverse()
    elif sort_type == 'name':
        items.sort(key=lambda x: name_of(x).lower(), reverse=reverse)
    elif sort_type == 'numeric':
        items.sort(key=lambda x: natural_sort_key(name_of(x)), reverse=reverse)
    elif sort_type == 'date':
        items.sort(key=mtime_of, reverse=reverse)
    return items


#: The manga Files list's right-click moves: (direction, menu text).
MOVE_ACTIONS = (
    ('up', "↑ Move Up One"),
    ('down', "↓ Move Down One"),
    ('top', "⇈ Move to Top"),
    ('bottom', "⇊ Move to Bottom"),
)


def move_destination(row, count, direction):
    """Row an item at *row* moves to ('up', 'down', 'top', 'bottom'); None when it stays."""
    if count < 2 or not 0 <= row < count:
        return None
    if direction == 'up':
        destination = max(0, row - 1)
    elif direction == 'down':
        destination = min(count - 1, row + 1)
    elif direction == 'top':
        destination = 0
    elif direction == 'bottom':
        destination = count - 1
    else:
        return None
    return None if destination == row else destination


def move_item(items, row, direction):
    """``(new list, destination row)`` after moving ``items[row]``; None when nothing moves."""
    items = list(items or [])
    destination = move_destination(row, len(items), direction)
    if destination is None:
        return None
    items.insert(destination, items.pop(row))
    return items, destination


def sort_button_text(sort_type, ascending):
    """(label, tooltip) of a sort button after sorting in that direction."""
    arrow = "↑" if ascending else "↓"
    if sort_type == 'name':
        return (f"{arrow} Name",
                f"Sort by filename ({'A-Z' if ascending else 'Z-A'}). Click to switch.")
    if sort_type == 'numeric':
        return (f"{arrow} Number",
                f"Sort numerically ({'1, 2, 10' if ascending else '10, 2, 1'}). Click to switch.")
    if sort_type == 'date':
        return (f"{arrow} Date",
                f"Sort by date ({'oldest first' if ascending else 'newest first'}). Click to switch.")
    return ("", "")
