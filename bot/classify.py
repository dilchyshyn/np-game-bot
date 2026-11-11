"""Класифікація клітинок за ознаками кольору: центр клітинки = що в ній лежить,
обідок клітинки = шари (лід, ґрати, желе).

Відтінки (OpenCV H, 0..179), виміряні на кадрах гри:
    червоний 0-5/174-179 · желе 6-17 · жовтий 18-29 · ґрати 36-53 · зелений 66-77
    лід 90-107 · синій 108-119 · фіолетовий 132-149
"""
from __future__ import annotations

import cv2
import numpy as np

from .config import Config
from .grid import Grid
from .solver import BLOCK, CAGE, EMPTY, ICE, ITEM, OUT, SPECIAL, State

PIECE_HUES = (((0, 5), (174, 179)), ((18, 29),), ((66, 77),), ((108, 119),), ((132, 149),))
JELLY = ((6, 17),)
CAGE_H = ((36, 53),)
ICE_RING = ((90, 101),)
ICE_RING_LIGHT = ((96, 107),)  # Android build renders the ice rim bluer
ICE_BODY = ((96, 107),)
PINK = ((164, 171),)            # pink block (level 26), between purple and the upper red band


class Feat:
    """Частки пікселів патча: за відтінками (серед насичених), білі, темні."""

    def __init__(self, hsv: np.ndarray, cfg: Config):
        px = hsv.reshape(-1, 3)
        self.n = max(len(px), 1)
        sat = px[(px[:, 1] > cfg.s_min) & (px[:, 2] > cfg.v_min)]
        self.hist = np.bincount(sat[:, 0], minlength=180)
        self.white = float(((px[:, 1] < 60) & (px[:, 2] > 150)).mean()) if len(px) else 0.0
        self.blank = float(((px[:, 1] < 30) & (px[:, 2] > 220)).mean()) if len(px) else 0.0
        self.dark = float((px[:, 2] < cfg.bg_v_max).mean()) if len(px) else 1.0

    def frac(self, bands) -> float:
        return float(sum(self.hist[lo:hi + 1].sum() for lo, hi in bands)) / self.n


def cell_feats(hsv: np.ndarray, cx: int, cy: int, pitch: float, cfg: Config) -> tuple[Feat, Feat]:
    a, b, i = int(pitch * 0.22), int(pitch * 0.5), int(pitch * 0.36)
    center = hsv[max(cy - a, 0):cy + a, max(cx - a, 0):cx + a]
    full = hsv[max(cy - b, 0):cy + b, max(cx - b, 0):cx + b]
    m = np.ones(full.shape[:2], bool)
    m[b - i:b + i, b - i:b + i] = False
    return Feat(center, cfg), Feat(full[m], cfg)


def classify_patch(cen: Feat, ring: Feat, light: bool = False) -> tuple[int | None, int, bool, int, bool]:
    """→ (вміст, шари, желе, міцність блокера, чи це брила льоду)."""
    cage = ring.frac(CAGE_H) > 0.30
    ice = ring.frac(ICE_RING_LIGHT if light else ICE_RING) > 0.15
    jelly = ring.frac(JELLY) > 0.25
    if light:
        if cen.blank > 0.85:                                  # bare page colour inside the outline
            return EMPTY, 0, False, 0, False
        if cen.white > 0.45 and 0.15 < cen.frac(PIECE_HUES[0]) < 0.5 and ring.white > 0.8:
            return ITEM, 0, False, 0, False                   # red NP logo on a white card
        if cen.frac(PINK) > 0.6:
            return BLOCK, 0, jelly, 1, False                  # pink block; hp to be confirmed by replay
    elif cen.dark > 0.8:
        return OUT, 0, False, 0, False
    if cen.frac(JELLY) > 0.6:
        return EMPTY, 0, True, 0, False
    if cen.white > 0.7 and ring.white > 0.35:
        return BLOCK, 0, jelly, 1, False                      # камінь
    fr = [cen.frac(b) for b in PIECE_HUES]
    best = int(np.argmax(fr))
    if fr[best] > (0.35 if cage else 0.6):
        return best, (CAGE if cage else 0) | (ICE if ice else 0), jelly, 0, False
    if cen.frac(ICE_BODY) > 0.5:
        return BLOCK, 0, jelly, 1, True                       # брила льоду
    if cen.white > 0.1 and cen.dark > 0.15:
        return BLOCK, 0, jelly, 2, False                      # смугастий блок / ящик
    return SPECIAL, 0, jelly, 0, False                        # ракета, пропелер тощо


def classify_cells(img: np.ndarray, grid: Grid, cfg: Config) -> State:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    R, C = grid.rows, grid.cols
    t = [[OUT] * C for _ in range(R)]
    ov = [[0] * C for _ in range(R)]
    hp = [[0] * C for _ in range(R)]
    jelly = [[False] * C for _ in range(R)]
    iceblocks = set()
    for r in range(R):
        for c in range(C):
            if not grid.present[r][c]:
                continue
            cx, cy = grid.center(r, c)
            t[r][c], ov[r][c], jelly[r][c], hp[r][c], ib = classify_patch(
                *cell_feats(hsv, cx, cy, grid.pitch, cfg), grid.light)
            if ib:
                iceblocks.add((r, c))
    return State(t, ov, hp, jelly, iceblocks)
