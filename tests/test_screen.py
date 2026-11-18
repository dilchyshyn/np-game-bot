"""Screen kind on real Android frames (downscaled 4x: the classifier works in screen fractions)."""
from pathlib import Path

import cv2
import pytest

from bot.screen import classify_screen, is_timed, play_button, win_button

DATA = Path(__file__).parent / "data"


@pytest.mark.parametrize("name, kind", [
    ("a_level22.png", "game"), ("a_level23.png", "game"), ("a_level24.png", "game"), ("a_level26.png", "game"),
    ("a_menu.png", "menu"), ("a_loss.png", "popup"), ("a_banner.png", "obscured"), ("a_win.png", "other"),
    ("a_timed.png", "game"),
    ("s_level_colors.png", "game"), ("s_level_jelly.png", "game"), ("s_menu.png", "menu"),
])
def test_screen_kind(name, kind):
    assert classify_screen(cv2.imread(str(DATA / name))) == kind


@pytest.mark.parametrize("name, timed", [("a_timed.png", True), ("a_level24.png", False), ("a_level22.png", False)])
def test_is_timed(name, timed):
    assert is_timed(cv2.imread(str(DATA / name))) is timed


@pytest.mark.parametrize("name, win, play", [
    ("a_win.png", True, False), ("a_menu.png", False, True), ("a_loss.png", False, False),
    ("a_level22.png", False, False), ("a_banner.png", False, False), ("a_timed.png", False, False),
    ("a_portals.png", False, False), ("tutorial.png", False, False),
    ("s_menu.png", False, True),
])
def test_between_levels_buttons(name, win, play):
    # a loss dialog has a red «Грати ще» button too: it must never pass as a win (no retries)
    img = cv2.imread(str(DATA / name))
    assert (win_button(img) is not None) is win
    assert (play_button(img) is not None) is play
