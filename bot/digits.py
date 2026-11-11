"""Reading the moves / time counter in the right header panel, no OCR.

Templates `data/counter_digits.png` (digits 0..9, 24×36 each) were cut from 2499 glyphs of recorded
frames of both accounts; greedy clustering gave exactly ten clusters, one per digit. A glyph is a
connected blob of red/orange pixels (the number turns orange when few moves are left) at least
22 % as tall as the panel strip (timer digits are smaller); the colon of "01:14" is shorter and skipped.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

COUNTER = (0.72, 0.150, 0.94, 0.215)      # number below the «Ходів» / «Час» caption
_TEMPLATES = None
MAX_DIFF = 0.12                            # mean abs difference to the best template (0..1)


def _templates() -> np.ndarray:
    global _TEMPLATES
    if _TEMPLATES is None:
        strip = cv2.imread(str(Path(__file__).with_name("data") / "counter_digits.png"), cv2.IMREAD_GRAYSCALE)
        _TEMPLATES = np.stack([strip[:, d * 24:(d + 1) * 24] for d in range(10)]).astype(np.float32) / 255
    return _TEMPLATES


def _glyphs(img: np.ndarray, roi) -> list[np.ndarray]:
    h, w = img.shape[:2]
    crop = img[int(roi[1] * h):int(roi[3] * h), int(roi[0] * w):int(roi[2] * w)]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = ((hsv[..., 1] > 90) & (hsv[..., 2] > 120) & ((hsv[..., 0] <= 25) | (hsv[..., 0] >= 170))).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    out = []
    for i in range(1, n):
        x, y, ww, hh, area = st[i]
        if hh < 0.22 * mask.shape[0] or area < 50:
            continue
        g = (lab[y:y + hh, x:x + ww] == i).astype(np.uint8) * 255
        out.append((x, cv2.resize(g, (24, 36), interpolation=cv2.INTER_AREA).astype(np.float32) / 255))
    return [g for _, g in sorted(out, key=lambda t: t[0])]


def read_digits(img: np.ndarray, roi=COUNTER) -> str | None:
    """Digits of the counter left to right, or None if any glyph matches no template well."""
    gl = _glyphs(img, roi)
    if not gl:
        return None
    t = _templates()
    out = []
    for g in gl:
        d = np.abs(t - g).mean(axis=(1, 2))
        k = int(np.argmin(d))
        if d[k] > MAX_DIFF:
            return None
        out.append(str(k))
    return "".join(out)


def read_counter(img: np.ndarray, timed: bool = False) -> int | None:
    """Moves left, or seconds left on a timed level ("01:14" → 74)."""
    s = read_digits(img)
    if s is None:
        return None
    if timed:
        if len(s) != 4:
            return None
        return int(s[:2]) * 60 + int(s[2:])
    return int(s)
