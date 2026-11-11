"""Counter digits on real frames."""
from pathlib import Path

import cv2
import pytest

from bot.digits import read_counter

DATA = Path(__file__).parent / "data"


@pytest.mark.parametrize("name, timed, value", [
    ("a_level24.png", False, 34), ("a_timed.png", True, 62),
])
def test_read_counter(name, timed, value):
    assert read_counter(cv2.imread(str(DATA / name)), timed) == value
