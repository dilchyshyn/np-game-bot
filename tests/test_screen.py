"""Screen kind on real Android frames (downscaled 4x: the classifier works in screen fractions)."""
from pathlib import Path

import cv2
import pytest

from bot.screen import classify_screen, is_timed

DATA = Path(__file__).parent / "data"


@pytest.mark.parametrize("name, kind", [
    ("a_level22.png", "game"), ("a_level23.png", "game"), ("a_level24.png", "game"), ("a_level26.png", "game"),
    ("a_menu.png", "menu"), ("a_loss.png", "popup"), ("a_banner.png", "obscured"), ("a_win.png", "other"),
    ("a_timed.png", "game"),
])
def test_screen_kind(name, kind):
    assert classify_screen(cv2.imread(str(DATA / name))) == kind


@pytest.mark.parametrize("name, timed", [("a_timed.png", True), ("a_level24.png", False), ("a_level22.png", False)])
def test_is_timed(name, timed):
    assert is_timed(cv2.imread(str(DATA / name))) is timed
