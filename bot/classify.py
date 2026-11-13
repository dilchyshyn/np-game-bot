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
from .solver import BALL, BLOCK, BOMB, CAGE, CONE, EMPTY, ICE, ICE2, ITEM, OUT, PROP, ROCKET_H, ROCKET_V, SPECIAL, State

PIECE_HUES = (((0, 5), (174, 179)), ((18, 29),), ((66, 77),), ((108, 119),), ((132, 149),))
JELLY = ((6, 17),)
CAGE_H = ((36, 53),)
ICE_RING = ((90, 101),)
ICE_RING_LIGHT = ((96, 107),)  # Android build renders the ice rim bluer
ICE_BODY = ((96, 107),)
# thick (2-hit) ice: its rim is paler than cracked ice — mean saturation of the saturated rim pixels
# of hue 90-107 (light theme, level 45): thick 0.53-0.55 × 255, cracked 0.59-0.61
ICE2_HUE = ((90, 107),)
ICE2_SAT_MAX = 0.57 * 255
PINK = ((164, 171),)            # pink block (level 26), between purple and the upper red band


class Feat:
    """Частки пікселів патча: за відтінками (серед насичених), білі, темні."""

    def __init__(self, hsv: np.ndarray, cfg: Config):
        px = hsv.reshape(-1, 3)
        self.n = max(len(px), 1)
        sat = px[(px[:, 1] > cfg.s_min) & (px[:, 2] > cfg.v_min)]
        self.hist = np.bincount(sat[:, 0], minlength=180)
        self.sat = sat
        self.white = float(((px[:, 1] < 60) & (px[:, 2] > 150)).mean()) if len(px) else 0.0
        self.blank = float(((px[:, 1] < 30) & (px[:, 2] > 220)).mean()) if len(px) else 0.0
        self.dark = float((px[:, 2] < cfg.bg_v_max).mean()) if len(px) else 1.0
        # unsaturated mid-grey (the dark inert boxes with a ✥ sign, 2026-11-13: 0.37; pieces 0.00-0.01)
        self.grey = float(((px[:, 1] < 50) & (px[:, 2] > 25) & (px[:, 2] < 110)).mean()) if len(px) else 0.0

    def frac(self, bands) -> float:
        return float(sum(self.hist[lo:hi + 1].sum() for lo, hi in bands)) / self.n

    def mean_s(self, bands) -> float:
        """Mean saturation of the saturated pixels within the hue bands (0 if none)."""
        m = np.zeros(len(self.sat), bool)
        for lo, hi in bands:
            m |= (self.sat[:, 0] >= lo) & (self.sat[:, 0] <= hi)
        return float(self.sat[m, 1].mean()) if m.any() else 0.0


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
    if light and cen.grey > 0.25 and len(cen.sat) < 0.05 * cen.n:   # taped tiles: grey too, but yellow
        # dark grey box with a red lid and a ✥ sign (level 59, 2026-11-13): never moves, never breaks,
        # takes no part in matches (user: "they do nothing") → treated as a hole
        return OUT, 0, False, 0, False
    if cen.white > 0.7 and ring.white > 0.35:
        # a white tile covers most of the rim: jelly shows only as a thin orange edge around it
        # (level 46: 0.07-0.12 with jelly, 0.00-0.05 without; user: the tile without jelly was visible)
        return BLOCK, 0, jelly or ring.frac(JELLY) > 0.06, 1, False   # камінь / біла плитка
    fr = [cen.frac(b) for b in PIECE_HUES]
    best = int(np.argmax(fr))
    # caged piece 0.47-0.66 with no other hue; a caged rocket shows 0.31-0.36 blue plus 0.18 yellow
    # and was read as a blue piece (2026-11-13, a swap the game refused)
    second = sorted(fr)[-2]
    if fr[best] > (0.4 if cage else 0.6) and not (cage and second > 0.1):
        thick = ice and light and ring.mean_s(ICE2_HUE) < ICE2_SAT_MAX
        return best, (CAGE if cage else 0) | (ICE if ice else 0) | (ICE2 if thick else 0), jelly, 0, False
    if cen.frac(ICE_BODY) > 0.5:
        return BLOCK, 0, jelly, 1, True                       # брила льоду
    if cen.white > 0.1 and cen.dark > 0.15:
        return BLOCK, 0, jelly, 2, False                      # смугастий блок / ящик
    # a special may sit in a cage too (green bars over a rocket, 2026-11-12): locked, can't be tapped
    return SPECIAL, CAGE if cage else 0, jelly, 0, False      # ракета, пропелер тощо


def special_kind(cell_hsv: np.ndarray) -> int:
    """Type of a special piece from its whole-cell patch (thresholds measured on Android frames):
    rocket = pale blue body with red cones on two opposite sides, bomb = red scanner gun with a
    dark window and a green grip, ball = many hues and little red, propeller = red blades all round
    with a blue hub; a traffic cone (an obstacle, not a special) also lands here."""
    hsv = cv2.resize(cell_hsv, (64, 64), interpolation=cv2.INTER_NEAREST)
    h = hsv[:, :, 0]
    sat = (hsv[:, :, 1] > 90) & (hsv[:, :, 2] > 80)
    red = ((h <= 5) | (h >= 172)) & sat
    blue_c = float(((h >= 100) & (h <= 125) & (hsv[:, :, 1] > 60))[20:44, 20:44].mean())
    tb = float(red[4:20, 16:48].mean() + red[44:60, 16:48].mean())
    lr = float(red[16:48, 4:20].mean() + red[16:48, 44:60].mean())
    if blue_c > 0.3 and min(tb, lr) < 0.15 and max(tb, lr) > 0.3:
        return ROCKET_V if tb > lr else ROCKET_H
    green = float(((h >= 40) & (h <= 85) & sat).mean())
    yellow = float(((h >= 18) & (h <= 32) & sat).mean())
    dark = float((hsv[:, :, 2] < 70).mean())
    r = float(red.mean())
    if r > 0.12 and dark > 0.012 and green > 0.04:
        return BOMB
    if r > 0.22:
        # a cone is red too, but has white stripes down the middle and no blue hub
        hub_blue = float(((h >= 90) & (h <= 125) & (hsv[:, :, 1] > 60) & (hsv[:, :, 2] > 80))[22:42, 22:42].mean())
        mid_white = float(((hsv[:, :, 1] < 40) & (hsv[:, :, 2] > 200))[16:48, 26:38].mean())
        if hub_blue < 0.05:
            return CONE if mid_white > 0.25 else SPECIAL
        return PROP
    # green 0.03: a ball on a portal cell (blue glow over its lower part) measured 0.039-0.041 and
    # flipped between BALL and SPECIAL on a still board (2026-11-12: board "never settled" for 20 s)
    if r < 0.12 and green > 0.03 and yellow > 0.06 and float(((h >= 100) & (h <= 125) & sat).mean()) > 0.03:
        return BALL
    return SPECIAL


def detect_walls(hsv: np.ndarray, grid: Grid) -> set:
    """Thin red bars on the border between two cells (light theme). A wall is a red line running the
    whole length of the border (sampled 0.6 pitch long, 0.12 wide) with no solid red on both sides of
    it; propellers, crate edges and the cone dispenser fail the "whole length" or "thin" test
    (all recordings: 43/44 wall borders found, 0 false)."""
    h = hsv[:, :, 0]
    red = ((h <= 6) | (h >= 172)) & (hsv[:, :, 1] > 120) & (hsv[:, :, 2] > 120)
    p = grid.pitch
    walls = set()
    for r in range(grid.rows):
        for c in range(grid.cols):
            if not grid.present[r][c]:
                continue
            x1, y1 = grid.center(r, c)
            for r2, c2 in ((r, c + 1), (r + 1, c)):
                if r2 >= grid.rows or c2 >= grid.cols or not grid.present[r2][c2]:
                    continue
                x2, y2 = grid.center(r2, c2)
                m, a, b = (red, (x1 + x2) / 2, y1) if c2 != c else (red.T, (y1 + y2) / 2, x1)
                band = m[int(b - p * .3):int(b + p * .3), int(a - p * .12):int(a + p * .12)]
                if band.size == 0:
                    continue
                prof = band.mean(axis=0)
                n = len(prof)
                narrow = m[int(b - p * .3):int(b + p * .3), int(a - p * .06):int(a + p * .06)].mean()
                side = max(prof[:int(n * .15)].mean(), prof[int(n * .85):].mean())
                if narrow > 0.3 and prof[int(n * .35):int(n * .65)].max() >= 0.95 and side < 0.85:
                    walls.add(frozenset(((r, c), (r2, c2))))
    return walls


def detect_portals(hsv: np.ndarray, grid: Grid) -> dict:
    """Portal bars: a thick red bar with a white arrow 0.58-0.76 pitch below the bottom cell of a
    column (exit) or above the top cell of a column (entry). The plain board outline is a one-pixel
    line at ~0.5 pitch, so it never fills that band (all recordings: 40/40 exits and entries on the
    portal level, 0 elsewhere). Exits and entries are paired left to right."""
    h = hsv[:, :, 0]
    red = ((h <= 6) | (h >= 172)) & (hsv[:, :, 1] > 120) & (hsv[:, :, 2] > 100)
    white = (hsv[:, :, 1] < 40) & (hsv[:, :, 2] > 220)
    p = grid.pitch
    ends = {True: [], False: []}
    for r in range(grid.rows):
        for c in range(grid.cols):
            if not grid.present[r][c]:
                continue
            x, y = grid.center(r, c)
            for below in (True, False):
                rr = r + 1 if below else r - 1
                if 0 <= rr < grid.rows and grid.present[rr][c]:
                    continue
                y0, y1 = (y + .58 * p, y + .76 * p) if below else (y - .76 * p, y - .58 * p)
                if y0 < 0 or y1 > hsv.shape[0]:
                    continue
                sl = (slice(int(y0), int(y1)), slice(int(x - .35 * p), int(x + .35 * p)))
                if red[sl].mean() > 0.6 and white[sl].mean() > 0.03:
                    ends[below].append((r, c))
    exits = sorted(ends[True], key=lambda rc: (rc[1], rc[0]))
    entries = sorted(ends[False], key=lambda rc: (rc[1], rc[0]))
    if len(exits) != len(entries):
        return {}
    return dict(zip(exits, entries))


def bonus_colour(hsv: np.ndarray, cx: int, cy: int, pitch: float, cfg: Config) -> int | None:
    """A "+5 ⏱" piece (timed levels) has a red band with white text across its middle, which makes
    the centre look red or unrecognisable. If the band is there, the piece colour is read from the
    strip above it. → colour index, or None if this is not a banded piece."""
    p = pitch
    band = hsv[int(cy - .1 * p):int(cy + .1 * p), int(cx - .42 * p):int(cx + .42 * p)]
    if band.size == 0:
        return None
    red = (((band[..., 0] <= 6) | (band[..., 0] >= 172)) & (band[..., 1] > 150) & (band[..., 2] > 150)).mean()
    white = ((band[..., 1] < 50) & (band[..., 2] > 220)).mean()
    if red < 0.4 or white < 0.08:
        return None
    top = Feat(hsv[int(cy - .38 * p):int(cy - .2 * p), int(cx - .3 * p):int(cx + .3 * p)], cfg)
    fr = [top.frac(b) for b in PIECE_HUES]
    best = int(np.argmax(fr))
    return best if fr[best] > 0.5 else None


def tile_hp(hsv: np.ndarray, cx: int, cy: int, pitch: float) -> int:
    """White bubble tile (light theme): 1 hit, +1 for yellow-black tape, +1 for a steel grating on top
    (user, level 9). Recordings: tape yellow 0.2-0.3 / steel 0; tape+grating yellow 0.1 / steel 0.2;
    plain and pink tiles 0 / 0."""
    p = pitch
    full = hsv[int(cy - .42 * p):int(cy + .42 * p), int(cx - .42 * p):int(cx + .42 * p)]
    h, s, v = full[..., 0], full[..., 1], full[..., 2]
    tape = ((h >= 15) & (h <= 32) & (s > 120) & (v > 120)).mean() > 0.05
    steel = ((h >= 95) & (h <= 125) & (s >= 25) & (s <= 110) & (v >= 90) & (v <= 220)).mean() > 0.1
    return 1 + int(tape) + int(steel)


def classify_cells(img: np.ndarray, grid: Grid, cfg: Config) -> State:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    R, C = grid.rows, grid.cols
    t = [[OUT] * C for _ in range(R)]
    ov = [[0] * C for _ in range(R)]
    hp = [[0] * C for _ in range(R)]
    jelly = [[False] * C for _ in range(R)]
    iceblocks = set()
    portals = detect_portals(hsv, grid) if grid.light else {}
    entries = set(portals.values())
    for r in range(R):
        for c in range(C):
            if not grid.present[r][c]:
                continue
            cx, cy = grid.center(r, c)
            # a portal tints the half of the cell next to its bar: sample the other half
            shift = int(grid.pitch * 0.2) * ((r, c) in entries) - int(grid.pitch * 0.2) * ((r, c) in portals)
            t[r][c], ov[r][c], jelly[r][c], hp[r][c], ib = classify_patch(
                *cell_feats(hsv, cx, cy + shift, grid.pitch, cfg), grid.light)
            if shift:
                ov[r][c] &= ~ICE                  # the portal's blue glow looks like an ice rim
            if ib:
                iceblocks.add((r, c))
            elif t[r][c] == BLOCK and grid.light:
                hp[r][c] = tile_hp(hsv, cx, cy, grid.pitch)
            if t[r][c] == SPECIAL:
                b = int(grid.pitch / 2)
                t[r][c] = special_kind(hsv[max(cy - b, 0):cy + b, max(cx - b, 0):cx + b])
            if t[r][c] in (0, 1, 2, 3, 4, SPECIAL) and grid.light:
                col = bonus_colour(hsv, cx, cy, grid.pitch, cfg)
                if col is not None:
                    t[r][c] = col
    walls = detect_walls(hsv, grid) if grid.light else set()
    return State(t, ov, hp, jelly, iceblocks, walls, portals)
