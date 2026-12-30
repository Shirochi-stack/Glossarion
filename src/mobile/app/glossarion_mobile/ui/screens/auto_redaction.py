"""Auto Redaction management (Settings › Response handling; desktop ``AutoRedactionDialog``).

The Refusal patterns page for the user's own words: keys ``auto_redaction_words`` (list) and
``auto_redaction_enabled`` (default False). What a word is and how a list file is read comes from the
shared ``auto_redaction`` module, which also redacts the requests. Every change is saved at once.
"""

from __future__ import annotations

from typing import Any, Iterable, Optional, Sequence

from glossarion_mobile.ui.screens.refusal_patterns import RefusalModel, RefusalPatternsScreen

__all__ = ["AutoRedactionModel", "AutoRedactionScreen"]


class AutoRedactionModel(RefusalModel):
    """Reads and writes the two Auto Redaction keys through the shared helpers (Flet-free)."""

    @property
    def service(self) -> Any:
        import auto_redaction

        return self._service_module or auto_redaction

    def _view(self) -> dict:
        keys = (self.service.ENABLED_KEY, self.service.WORDS_KEY)
        return {key: self.store.get(key) for key in keys if self.store.has(key)}

    def defaults(self) -> list:
        return []

    def patterns(self) -> list:
        return self.service.load_words(self._view())

    def set_patterns(self, patterns: Sequence[str]) -> None:
        self.store.set(self.service.WORDS_KEY, list(patterns))

    def enabled(self) -> bool:
        return self.service.load_enabled(self._view())

    def set_enabled(self, value: bool) -> None:
        self.store.set(self.service.ENABLED_KEY, bool(value))

    def add(self, text: str) -> Optional[str]:
        words = self.patterns()
        if not self.service.add_word(words, text):
            return None
        self.set_patterns(words)
        return words[0]

    def edit(self, old: str, text: str) -> bool:
        words = self.patterns()
        if not self.service.edit_word(words, old, text):
            return False
        self.set_patterns(words)
        return True

    def read_file(self, path: str) -> list:
        return self.service.read_word_file(path)

    def merge_lines(self, lines: Iterable[str]) -> tuple:
        words = self.patterns()
        added, skipped = self.service.merge_word_lines(words, lines)
        if added:
            self.set_patterns(words)
        return added, skipped


class AutoRedactionScreen(RefusalPatternsScreen):
    title = "Auto Redaction management"
    item = "word"
    items = "words"
    about = ("Words and phrases to hide from the AI. Each one is sent as a placeholder such as <Context_0001>, and "
             "your own word is put back in the reply. Only the words below are redacted (case-insensitive). The "
             "glossary is not redacted.")
    add_hint = "Add a word or phrase"
    load_title = "Load Words"
    reset_label, reset_icon = "Clear all", "CLEAR_ALL"
    reset_confirm = ("Clear All", "Remove every word from the list?", "Clear")
    reset_done = "Word list cleared"

    def build_switches(self) -> list:
        from glossarion_mobile.ui.theme import toggle

        self.enable_switch = toggle(label="Enable Auto Redaction", value=self.model.enabled(),
                                    on_change=lambda e: self.model.set_enabled(bool(e.control.value)))
        return [self.enable_switch]
