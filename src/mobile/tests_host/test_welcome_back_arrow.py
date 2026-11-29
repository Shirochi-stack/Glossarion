"""Welcome: the app bar's arrow (and Android back) goes to the previous page like the Back button; only the
first page leaves Welcome (owner 2026-11-29: it left Welcome and the screen flickered)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

MOBILE_DIR = Path(__file__).resolve().parents[1]
for entry in (str(MOBILE_DIR / "app"), str(MOBILE_DIR.parent)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

pytest.importorskip("flet")

from glossarion_mobile.ui.router import parse_route  # noqa: E402
from glossarion_mobile.ui.screens.base import build_screen_view, intercepts_back  # noqa: E402
from glossarion_mobile.ui.screens.welcome import WelcomeScreen  # noqa: E402


def test_arrow_steps_back_a_page_and_leaves_only_from_the_first():
    screen = WelcomeScreen(parse_route("/welcome"))
    assert intercepts_back(screen)
    screen.get_body()
    screen.next()
    screen.next()
    assert screen.flow.step_id == "permissions"
    assert screen.handle_back() is True
    assert screen.flow.step_id == "language_glossary"
    assert screen.handle_back() is True
    assert screen.flow.step_id == "sign_in"
    assert screen.handle_back() is False  # the first page: the arrow leaves Welcome


def test_welcome_view_asks_the_screen_before_popping():
    screen = WelcomeScreen(parse_route("/welcome"))
    view = build_screen_view(screen, "/welcome")
    assert view.can_pop is False and view.on_confirm_pop is not None
