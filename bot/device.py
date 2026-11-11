"""Шар пристрою: знімок екрана та свайпи через ADB."""
from __future__ import annotations

import subprocess
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from .config import Config


class DeviceError(RuntimeError):
    pass


def _adb(cfg: Config, *args: str, timeout: float = 15.0) -> bytes:
    cmd = ["adb"] + (["-s", cfg.serial] if cfg.serial else []) + list(args)
    try:
        res = subprocess.run(cmd, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        raise DeviceError(f"adb не відповів за {timeout} с: {' '.join(args)}") from e
    if res.returncode != 0:
        raise DeviceError(res.stderr.decode(errors="replace").strip() or "помилка adb")
    return res.stdout


def screenshot(cfg: Config) -> np.ndarray:
    """Current screen frame, BGR.

    Raw RGBA from `screencap`, gzip -1 on the phone: lossless and ~0.5 s per frame instead of
    ~0.8 s for `screencap -p` (PNG encoding on the phone is slow; raw 13 MB over USB 2.0 is slower)."""
    raw = _adb(cfg, "exec-out", "screencap | gzip -1")
    try:
        img = decode_raw(zlib.decompress(raw, 31))
    except (zlib.error, ValueError) as e:
        raise DeviceError(f"не вдалося декодувати знімок екрана (пристрій заблоковано?): {e}") from e
    return img


def decode_raw(data: bytes) -> np.ndarray:
    """`screencap` raw output → BGR. Header: width, height, format (1 = RGBA_8888) and, on newer
    Android, a colour-space word; its size is whatever precedes width*height*4 pixel bytes."""
    w, h, fmt = np.frombuffer(data[:12], "<u4")
    head = len(data) - int(w) * int(h) * 4
    if fmt != 1 or head not in (12, 16):
        raise ValueError(f"unexpected screencap header: {w}x{h} format {fmt}, header {head} B")
    rgba = np.frombuffer(data, np.uint8, offset=head).reshape(int(h), int(w), 4)
    return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)


def swipe(cfg: Config, p1: tuple[int, int], p2: tuple[int, int]) -> None:
    if p1 == p2:                                       # tap (activates a special piece)
        _adb(cfg, "shell", "input", "tap", str(p1[0]), str(p1[1]))
        return
    _adb(cfg, "shell", "input", "swipe",
         str(p1[0]), str(p1[1]), str(p2[0]), str(p2[1]), str(cfg.swipe_ms))


def frame_diff(a: np.ndarray, b: np.ndarray, roi=None) -> float:
    """Частка (%) помітно змінених пікселів між кадрами, лише в межах roi (частки екрана).

    Рахуємо саме частку, а не середню різницю: одна фігурка, що падає, — це мала площа,
    і в середньому по кадру вона губиться. Маскот і таймери поза roi не заважають.
    """
    if a.shape != b.shape:
        return 100.0
    if roi is not None:
        h, w = a.shape[:2]
        x0, y0, x1, y1 = int(roi[0] * w), int(roi[1] * h), int(roi[2] * w), int(roi[3] * h)
        a, b = a[y0:y1, x0:x1], b[y0:y1, x0:x1]
    d = cv2.absdiff(a, b).max(axis=2)
    return float((d > 40).mean()) * 100.0


def wait_stable(cfg: Config, state_of=None, strict: bool = False) -> np.ndarray | None:
    """Takes frames until the board settles (animations and cascades finished).

    Stable = few changed pixels inside the board area AND (if `state_of` is given) the same
    recognised state on two consecutive frames: ice glints add pixel noise but do not change the
    recognised board, a cascade tail does. After `cfg.stable_timeout` returns the last frame, or
    None if `strict` — the live loop must never decide on a board that is still moving (first live
    dry run: a long special chain outlasted the timeout and a mid-explosion frame was used).

    The next screenshot is taken in the background while the current one is recognised (capture
    ~0.5 s, recognition ~0.15 s). Only frames started inside this call are used, so nothing taken
    before a swipe can leak in; the capture still in flight on return is discarded.
    """
    pool = ThreadPoolExecutor(1)
    pending = pool.submit(screenshot, cfg)

    def grab():
        nonlocal pending
        img = pending.result()
        pending = pool.submit(screenshot, cfg)
        return img

    try:
        deadline = time.monotonic() + cfg.stable_timeout
        prev = grab()
        prev_key = state_of(prev) if state_of else None
        same = 0            # consecutive frame pairs with an identical recognised state
        while True:
            cur = grab()
            cur_key = state_of(cur) if state_of else None
            same = same + 1 if cur_key == prev_key else 0
            diff = frame_diff(prev, cur, cfg.board_roi)
            # the game's own idle hint (pulsing pieces) and portal glow keep 1-1.7% of the board
            # changing forever; such a "noisy but still" board needs one more identical state
            if same and (diff < cfg.stable_diff
                         or (diff < cfg.stable_diff_noisy and same >= 2 and state_of)):
                return cur
            if time.monotonic() > deadline:
                return None if strict else cur
            prev, prev_key = cur, cur_key
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
