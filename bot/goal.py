"""Ціль рівня: з командного рядка (--target) або з іконок на панелі «Цілі».

Іконки цілей — це ті самі об'єкти, що й на полі (фігурка кольору, брила льоду, желе),
тому впізнаємо їх за відтінком, без OCR. Число в бейджі не читаємо: боту досить знати,
ЩО збирати.
"""
from __future__ import annotations

import cv2
import numpy as np

from .classify import ICE_BODY, JELLY, PIECE_HUES, Feat
from .config import Config
from .grid import _roi
from .solver import COLORS, Goal


# counter badge on a goal icon (periwinkle circle): HSV low/high, measured on Android frames
BADGE = ((112, 95, 190), (117, 160, 255))
# the NP-logo item icon is several small red arrows on a white card, each smaller than a piece icon
LOGO_PARTS = 3


def parse_targets(spec: str) -> Goal:
    """'red,blue,ice' → Goal. Допустимо: red yellow green blue purple ice jelly blocks."""
    goal = Goal()
    for name in filter(None, (s.strip().lower() for s in spec.split(","))):
        if name in COLORS:
            goal.colors.add(COLORS.index(name))
        elif name in ("ice", "jelly", "blocks", "drop"):
            setattr(goal, name, True)
        else:
            raise SystemExit(f"Невідома ціль «{name}». Доступні: {', '.join(COLORS)}, ice, jelly, blocks, drop")
    return goal


def describe(goal: Goal) -> str:
    parts = [COLORS[c] for c in sorted(goal.colors)]
    parts += [n for n in ("ice", "jelly", "blocks", "drop") if getattr(goal, n)]
    return ", ".join(parts) or "невідома"


def read_goal(img: np.ndarray, cfg: Config) -> Goal:
    x0, y0, x1, y1 = _roi(img, cfg.goal_roi)
    hsv = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, cfg.s_min, cfg.v_min), (180, 255, 255))
    mask[cv2.inRange(hsv, *BADGE) > 0] = 0             # counter badge is not a goal icon
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    goal = Goal()
    min_side = 0.03 * img.shape[1]
    logo_parts = 0
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if min(w, h) < min_side:
            if min(w, h) > min_side * 0.4 and Feat(hsv[y:y + h, x:x + w], cfg).frac(PIECE_HUES[0]) > 0.4:
                logo_parts += 1
            continue                                   # бейдж із числом, шум
        f = Feat(hsv[y:y + h, x:x + w], cfg)
        scores = {("color", i): f.frac(b) for i, b in enumerate(PIECE_HUES)}
        scores[("ice", 0)] = f.frac(ICE_BODY)
        scores[("jelly", 0)] = f.frac(JELLY)
        (kind, idx), s = max(scores.items(), key=lambda kv: kv[1])
        if s < 0.3:
            continue
        if kind == "color":
            goal.colors.add(idx)
        else:
            setattr(goal, kind, True)
    if logo_parts >= LOGO_PARTS and not goal.known():
        goal.drop = True
    return goal
