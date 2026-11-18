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


GETEVENT = """
add device 1: /dev/input/event0
  name:     "gpio-keys"
  events:
    KEY (0001): KEY_VOLUMEDOWN        KEY_VOLUMEUP
  input props:
    <none>
add device 2: /dev/input/event3
  name:     "xiaomi-touch"
  events:
    KEY (0001): BTN_TOUCH             BTN_TOOL_FINGER
    ABS (0003): ABS_MT_SLOT           : value 0, min 0, max 9, fuzz 0, flat 0, resolution 0
                ABS_MT_TOUCH_MAJOR    : value 0, min 0, max 255, fuzz 0, flat 0, resolution 0
                ABS_MT_POSITION_X     : value 0, min 0, max 12199, fuzz 0, flat 0, resolution 0
                ABS_MT_POSITION_Y     : value 0, min 0, max 27119, fuzz 0, flat 0, resolution 0
                ABS_MT_TRACKING_ID    : value 0, min 0, max 65535, fuzz 0, flat 0, resolution 0
  input props:
    INPUT_PROP_DIRECT
"""


def test_touchscreen_found_and_scaled():
    from bot.device import parse_getevent, pick_touch, sendevent_swipe_cmd
    t = pick_touch(parse_getevent(GETEVENT), 1220, 2712)
    assert t.dev == "/dev/input/event3" and (t.max_x, t.max_y) == (12199, 27119)
    assert t.major and not t.pressure
    assert t.scale((610, 1356)) == (6100, 13560)
    cmd = sendevent_swipe_cmd(t, (100, 1000), (220, 1000))
    parts = cmd.split("; ")
    assert parts[0] == "sendevent /dev/input/event3 3 47 0"
    assert "sendevent /dev/input/event3 3 53 1000" in parts and "sendevent /dev/input/event3 3 53 2200" in parts
    assert parts.index("sleep 0.12") < parts.index("sendevent /dev/input/event3 3 53 2200")
    assert parts[-4:] == ["sendevent /dev/input/event3 3 57 4294967295", "sendevent /dev/input/event3 1 330 0",
                          "sendevent /dev/input/event3 1 325 0", "sendevent /dev/input/event3 0 0 0"]
    tap = sendevent_swipe_cmd(t, (100, 1000), (100, 1000)).split("; ")
    assert "sleep 0.12" not in tap and tap.count("sendevent /dev/input/event3 0 0 0") == 2
