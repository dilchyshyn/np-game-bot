"""Which screen is this frame: the level itself or something the bot must not swipe on.

Layout heuristics only (fractions of the screen, Android build with the light theme):
    game      header with the white «Цілі» and «Ходів» panels on the plain page background
    obscured  game screen with something drawn over the header (notification banner, chat bubble)
    popup     dimmed game screen with a dialog (lost level, hints)
    menu      main menu (dark arena picture on top)
    other     win screen, loading, anything else
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

PAGE = (245, 242, 242)                    # page background, BGR
GOAL_PANEL = (0.05, 0.13, 0.21, 0.145)    # top strip of the «Цілі» panel: white with the black caption
MOVES_PANEL = (0.74, 0.13, 0.92, 0.145)
GAP = (0.02, 0.098, 0.98, 0.112)          # page strip between the title bar and the panels
ARENA = (0.1, 0.1, 0.9, 0.16)             # menu: dark blue picture here


def _crop(img: np.ndarray, frac) -> np.ndarray:
    h, w = img.shape[:2]
    return img[int(frac[1] * h):int(frac[3] * h), int(frac[0] * w):int(frac[2] * w)].astype(np.int16)


def _near(px: np.ndarray, colour, tol: int = 10) -> float:
    return float((np.abs(px - np.array(colour)).max(axis=2) <= tol).mean())


def classify_screen(img: np.ndarray) -> str:
    gap = _crop(img, GAP)
    med = np.median(gap.reshape(-1, 3), axis=0)
    grey = med.max() - med.min() < 12
    panels = min(_near(_crop(img, GOAL_PANEL), (255, 255, 255)), _near(_crop(img, MOVES_PANEL), (255, 255, 255)))
    if _near(gap, PAGE) > 0.97:
        return "game" if panels > 0.6 else "other"
    if panels > 0.6:
        return "obscured"
    if grey and 120 < med.max() < 225 and _near(gap, med) > 0.9:
        return "popup"
    arena = np.median(_crop(img, ARENA).reshape(-1, 3), axis=0)
    if arena[0] > arena[2] + 25 and arena.max() < 150:
        return "menu"
    return "obscured" if _near(gap, PAGE) > 0.3 else "other"


COUNTER_LABEL = (0.70, 0.130, 0.98, 0.158)   # caption above the counter in the right header panel


def is_timed(img: np.ndarray) -> bool:
    """Timed level: the right header panel says «Час» (a countdown) instead of «Ходів» (moves).
    Told apart by the caption's width, no OCR: «Час» ≈ 0.065 of the screen width, «Ходів» ≈ 0.102
    (measured on 700+ frames of both accounts)."""
    roi = _crop(img, COUNTER_LABEL)
    dark = (roi.max(axis=2) < 110) & (roi.max(axis=2) - roi.min(axis=2) < 40)
    cols = np.flatnonzero(dark.sum(axis=0) >= 2)
    if not len(cols):
        return False
    return bool(0.05 < (cols[-1] - cols[0] + 1) / img.shape[1] < 0.085)


# --- screens between levels (unattended play) -------------------------------------------------
# Win screen: plain page, «Рівень № N» pill, «Чудова робота!», a full-width red «До головного меню»
# button at y ≈ 0.92. Loss is a dimmed dialog with a red «Грати ще» button ("popup") — it must never
# be mistaken for a win, so a win needs the title (template match) and an undimmed page as well.
# Menu: red «Грати · Рівень N» button at y ≈ 0.875.
_W = 305                                   # frames are matched at quarter width (as tests/data)
_TITLE = None
WIN_TITLE_Y = (0.43, 0.54)
WIN_BUTTON_Y = (0.88, 0.96)
PLAY_BUTTON_Y = (0.80, 0.95)


def _small(img: np.ndarray) -> np.ndarray:
    if img.shape[1] == _W:
        return img
    return cv2.resize(img, (_W, round(img.shape[0] * _W / img.shape[1])), interpolation=cv2.INTER_AREA)


def _red_bar(img: np.ndarray, y_range) -> tuple[float, float] | None:
    """Centre (fractions) of a solid red button spanning ≥ 85 % of the width inside `y_range`."""
    h, w = img.shape[:2]
    y0, y1 = int(y_range[0] * h), int(y_range[1] * h)
    px = img[y0:y1].astype(np.int16)
    red = (px[..., 2] > 170) & (px[..., 1] < 100) & (px[..., 0] < 100)
    rows = np.flatnonzero(red.mean(axis=1) > 0.85)
    if len(rows) < 0.025 * h:              # a button is ~0.05 of the screen tall
        return None
    return 0.5, (y0 + (rows[0] + rows[-1]) / 2) / h


def win_button(img: np.ndarray) -> tuple[float, float] | None:
    """Tap point (fractions) of «До головного меню» on a win screen, else None."""
    global _TITLE
    sm = _small(img)
    if classify_screen(sm) == "popup":
        return None
    if _TITLE is None:
        _TITLE = cv2.imread(str(Path(__file__).parent / "data" / "win_title.png"), cv2.IMREAD_GRAYSCALE)
    h = sm.shape[0]
    band = cv2.cvtColor(sm[int(WIN_TITLE_Y[0] * h):int(WIN_TITLE_Y[1] * h)], cv2.COLOR_BGR2GRAY)
    if band.shape[0] < _TITLE.shape[0] or band.shape[1] < _TITLE.shape[1]:
        return None                    # not a portrait phone frame (screen off / rotated): crashed the bot
    if cv2.matchTemplate(band, _TITLE, cv2.TM_CCOEFF_NORMED).max() < 0.7:
        return None
    return _red_bar(sm, WIN_BUTTON_Y)


def play_button(img: np.ndarray) -> tuple[float, float] | None:
    """Tap point (fractions) of «Грати · Рівень N» in the main menu, else None (also while the
    button is still pale, fading in)."""
    sm = _small(img)
    if classify_screen(sm) != "menu":
        return None
    return _red_bar(sm, PLAY_BUTTON_Y)
