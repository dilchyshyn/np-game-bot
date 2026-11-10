import numpy as np

from bot import device
from bot.config import Config


def frame(board=0, mascot=0):
    img = np.zeros((1000, 500, 3), np.uint8)
    img[400:500, 100:300] = board        # кілька фігурок у зоні поля (~8% її площі)
    img[50:150, 200:300] = mascot        # маскот угорі, поза зоною поля
    return img


def test_frame_diff_ignores_changes_outside_board():
    cfg = Config()
    assert device.frame_diff(frame(mascot=0), frame(mascot=255), cfg.board_roi) == 0.0
    assert device.frame_diff(frame(board=0), frame(board=255), cfg.board_roi) > 0.0


def test_wait_stable_needs_same_state_twice(monkeypatch):
    # пікселі вже тихі, але розпізнаний стан ще змінюється (хвіст каскаду)
    frames = iter([frame(), frame(), frame(), frame()])
    states = iter(["a", "b", "c", "c"])
    monkeypatch.setattr(device, "screenshot", lambda cfg: next(frames))
    calls = []

    def state_of(img):
        calls.append(1)
        return next(states)

    device.wait_stable(Config(), state_of)
    assert len(calls) == 4


def test_wait_stable_waits_for_pixels_to_settle(monkeypatch):
    seq = [frame(board=0), frame(board=255), frame(board=0), frame(board=0)]
    it = iter(seq)
    monkeypatch.setattr(device, "screenshot", lambda cfg: next(it))
    out = device.wait_stable(Config())
    assert out is seq[3]
