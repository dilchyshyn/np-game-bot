"""Glove boosters: three buttons under the board (left = Hook clears a row, middle = Jab clears one
cell, right = Uppercut clears a column — level 1 tutorial). Use: tap the glove, then tap a board cell.
A glove does not spend a move (tutorial: «Ходів 30» unchanged, ice goal 16 → 12). Counts are per
account, shown on a small red plate under each button (grey with 0 when none are left).
"""
from __future__ import annotations

import cv2
import numpy as np

from .goal import _badge_templates

HOOK, JAB, UPPERCUT = "hook", "jab", "uppercut"
GLOVES = (HOOK, JAB, UPPERCUT)
BUTTON_X = {HOOK: 0.30, JAB: 0.50, UPPERCUT: 0.70}   # screen fractions
PLATE_YS = (0.946, 0.880)                            # 0.946 (Xiaomi/gesture nav), 0.880 (Samsung/3-button nav)
BUTTON_OFFSET_Y = 0.034                              # distance from plate center up to button center
NAMES = {HOOK: "хук (рядок)", JAB: "джеб (клітинка)", UPPERCUT: "аперкот (стовпчик)"}
_ACTIVE_PLATE_Y = 0.946


def button(img_shape, glove: str) -> tuple[int, int]:
    h, w = img_shape[:2]
    return int(BUTTON_X[glove] * w), int((_ACTIVE_PLATE_Y - BUTTON_OFFSET_Y) * h)


def read_counts(img: np.ndarray) -> dict[str, int | None]:
    """Gloves left per button (None if the plate can't be read)."""
    global _ACTIVE_PLATE_Y
    h, w = img.shape[:2]
    t = _badge_templates()
    for plate_y in PLATE_YS:
        out = {}
        for g in GLOVES:
            x, y = int(BUTTON_X[g] * w), int(plate_y * h)
            crop = cv2.cvtColor(img[y - int(.014 * h):y + int(.014 * h), x - int(.04 * w):x + int(.04 * w)], cv2.COLOR_BGR2HSV)
            white = ((crop[..., 1] < 60) & (crop[..., 2] > 225)).astype(np.uint8)
            n, lab, st, _ = cv2.connectedComponentsWithStats(white, 8)
            glyphs = []
            for j in range(1, n):
                gx, gy, gw, gh, ga = st[j]
                if gh < 0.25 * crop.shape[0] or ga < 8 or gx == 0 or gy == 0 or gx + gw >= crop.shape[1] or gy + gh >= crop.shape[0]:
                    continue
                gl = (lab[gy:gy + gh, gx:gx + gw] == j).astype(np.uint8) * 255
                glyphs.append((gx, cv2.resize(gl, (16, 24), interpolation=cv2.INTER_AREA).astype(np.float32) / 255))
            digits = ""
            for _, gl in sorted(glyphs, key=lambda q: q[0]):
                d = np.abs(t - gl).mean(axis=(1, 2))
                k = int(np.argmin(d))
                if d[k] > 0.18:
                    digits = ""
                    break
                digits += str(k)
            out[g] = int(digits) if digits else None
        if any(v is not None for v in out.values()):
            _ACTIVE_PLATE_Y = plate_y
            return out
    return {g: None for g in GLOVES}
