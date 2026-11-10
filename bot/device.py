"""Шар пристрою: знімок екрана та свайпи через ADB."""
from __future__ import annotations

import subprocess
import time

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
    """Поточний кадр екрана у форматі BGR."""
    png = _adb(cfg, "exec-out", "screencap", "-p")
    img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise DeviceError("не вдалося декодувати знімок екрана (пристрій заблоковано?)")
    return img


def swipe(cfg: Config, p1: tuple[int, int], p2: tuple[int, int]) -> None:
    _adb(cfg, "shell", "input", "swipe",
         str(p1[0]), str(p1[1]), str(p2[0]), str(p2[1]), str(cfg.swipe_ms))


def frame_diff(a: np.ndarray, b: np.ndarray) -> float:
    """Середня абсолютна різниця двох кадрів на зменшеній копії (0..255)."""
    if a.shape != b.shape:
        return 255.0
    sa = cv2.resize(a, (0, 0), fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    sb = cv2.resize(b, (0, 0), fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    return float(cv2.absdiff(sa, sb).mean())


def wait_stable(cfg: Config) -> np.ndarray:
    """Знімає кадри, доки два сусідні не збігаються (анімації та каскади завершились).

    Після тайм-ауту повертає останній кадр — у грі можуть бути нескінченні фонові анімації.
    """
    deadline = time.monotonic() + cfg.stable_timeout
    prev = screenshot(cfg)
    while True:
        cur = screenshot(cfg)
        if frame_diff(prev, cur) < cfg.stable_diff or time.monotonic() > deadline:
            return cur
        prev = cur
