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


def test_decode_raw_screencap():
    rgba = np.zeros((3, 2, 4), np.uint8)
    rgba[..., 0], rgba[..., 2], rgba[..., 3] = 200, 10, 255          # red-ish, opaque
    for header in (np.array([2, 3, 1], "<u4"), np.array([2, 3, 1, 1], "<u4")):   # old / new Android
        img = device.decode_raw(header.tobytes() + rgba.tobytes())
        assert img.shape == (3, 2, 3) and tuple(img[0, 0]) == (10, 0, 200)   # BGR


def test_wait_stable_never_returns_a_frame_started_before_the_call(monkeypatch):
    # the prefetched capture still in flight when wait_stable returns (e.g. taken before a swipe)
    # must not be used by the next call
    import time
    started = []

    def shot(cfg):
        started.append(time.monotonic())
        time.sleep(0.02)
        img = frame()
        img[0, 0] = len(started)          # frame id
        return img

    monkeypatch.setattr(device, "screenshot", shot)
    cfg = Config()
    device.wait_stable(cfg)
    t_call = time.monotonic()
    img = device.wait_stable(cfg)
    assert started[int(img[0, 0, 0]) - 1] >= t_call


def test_wait_stable_strict_gives_none_on_a_board_that_keeps_moving(monkeypatch):
    n = iter(range(10 ** 6))
    monkeypatch.setattr(device, "screenshot", lambda cfg: frame(board=next(n) % 2 * 255))
    cfg = Config()
    cfg.stable_timeout = 0.05
    assert device.wait_stable(cfg, strict=True) is None
    assert device.wait_stable(cfg) is not None


def test_swipe_is_a_held_finger_gesture():
    from bot.device import swipe_cmd
    cmd = swipe_cmd((735, 2004), (860, 2004))
    assert cmd.startswith("input motionevent DOWN 735 2004; sleep 0.12;")
    assert cmd.endswith("input motionevent UP 860 2004")
    assert "MOVE 860 2004" in cmd
