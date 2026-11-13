"""Динамічний пошук ігрового поля: без жорсткого розміру чи форми сітки.

1. Кольорові фігурки — насичені блоби однакового розміру → крок і фаза решітки.
2. Кожен вузол решітки в зоні поля перевіряється на «не фон»: так у поле потрапляють
   і каміння, і окремі острови, а дірки лишаються поза ним.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import Config


@dataclass
class Grid:
    ox: float                   # центр клітинки (0, 0), px
    oy: float
    pitch: float                # крок сітки, px (клітинки квадратні)
    present: list[list[bool]]   # чи є у вузлі щось, крім фону
    light: bool = False         # light page background (Android build): board = inside the outline

    @property
    def rows(self) -> int:
        return len(self.present)

    @property
    def cols(self) -> int:
        return len(self.present[0])

    def center(self, r: int, c: int) -> tuple[int, int]:
        """Матриця (рядок, стовпець) → піксель на екрані."""
        return int(round(self.ox + c * self.pitch)), int(round(self.oy + r * self.pitch))


def _roi(img: np.ndarray, frac) -> tuple[int, int, int, int]:
    h, w = img.shape[:2]
    return int(frac[0] * w), int(frac[1] * h), int(frac[2] * w), int(frac[3] * h)


def _circular_offset(x: np.ndarray, pitch: float) -> float:
    """Фаза решітки: «середнє» x mod pitch, стійке до переходу через 0."""
    ang = 2 * np.pi * (x % pitch) / pitch
    mean = np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())
    return float((mean % (2 * np.pi)) * pitch / (2 * np.pi))


def _fit_lattice(pts: np.ndarray, pitch: float) -> tuple[float, float, float]:
    """Уточнює (ox, oy, pitch) методом найменших квадратів зі спільним кроком по обох осях."""
    ox = oy = 0.0
    for _ in range(3):
        ox, oy = _circular_offset(pts[:, 0], pitch), _circular_offset(pts[:, 1], pitch)
        ci = np.round((pts[:, 0] - ox) / pitch)
        ri = np.round((pts[:, 1] - oy) / pitch)
        dc, dr = ci - ci.mean(), ri - ri.mean()
        den = float((dc ** 2).sum() + (dr ** 2).sum())
        if den == 0:
            break
        pitch = float(((dc * (pts[:, 0] - pts[:, 0].mean())).sum()
                       + (dr * (pts[:, 1] - pts[:, 1].mean())).sum()) / den)
        ox = float(pts[:, 0].mean() - pitch * ci.mean())
        oy = float(pts[:, 1].mean() - pitch * ri.mean())
    return ox, oy, pitch


LIGHT_BG = 150      # min BGR channel of the page background to call it "light"
BG_TOL = 16         # max channel distance from the background colour to still be background


def _inside_outline(bgr: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """Light theme: the board is a region enclosed by a thin red outline; cells inside and the
    page outside have the same colour. Background pixels connected to the ROI border are outside;
    everything else (pieces, outline, enclosed background) is inside."""
    bglike = (np.abs(bgr.astype(np.int16) - bg.astype(np.int16)).max(axis=2) < BG_TOL).astype(np.uint8)
    _, labels = cv2.connectedComponents(bglike, connectivity=4)
    edge = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    outer = np.unique(edge[edge > 0])
    return (~(np.isin(labels, outer) & (bglike > 0))).astype(np.uint8)


def _drop_holes(occ: dict, bgr: np.ndarray, hsv: np.ndarray, bg: np.ndarray,
                ox: float, oy: float, pitch: float) -> None:
    """Light theme: a hole fully enclosed by the outline (or by outline + cages) looks exactly like
    an empty board cell. A blank node stays on the board only if it is linked to a non-blank node
    through cell borders that carry no outline; a border hidden under a cage or ice proves nothing."""
    h, w = hsv.shape[:2]
    a = int(pitch * 0.22)

    def blank(r, c):
        cx, cy = int(ox + c * pitch), int(oy + r * pitch)
        p = bgr[max(cy - a, 0):cy + a, max(cx - a, 0):cx + a].astype(np.int16)
        # 3x tolerance: faint glows (hints, level-start effects) still count as blank
        return p.size > 0 and (np.abs(p - bg.astype(np.int16)).max(axis=2) < 3 * BG_TOL).mean() > 0.85

    def open_border(n1, n2):
        mx = ox + (n1[1] + n2[1]) / 2 * pitch
        my = oy + (n1[0] + n2[0]) / 2 * pitch
        along, across = int(pitch * 0.2), max(int(pitch * 0.06), 4)
        dx, dy = (across, along) if n1[0] == n2[0] else (along, across)
        p = hsv[max(int(my) - dy, 0):int(my) + dy, max(int(mx) - dx, 0):int(mx) + dx].reshape(-1, 3)
        if not len(p):
            return False
        sat = p[p[:, 1] > 100]
        red = ((sat[:, 0] <= 6) | (sat[:, 0] >= 172)).sum() / len(p)
        # cage bars (hue 36-53) and ice (hue 90-107) lie over the border and can hide the outline
        cover = (((sat[:, 0] >= 36) & (sat[:, 0] <= 53)) | ((sat[:, 0] >= 90) & (sat[:, 0] <= 107))).sum() / len(p)
        return red < 0.08 and cover < 0.15

    blanks = {n for n in occ if blank(*n)}
    keep = set()
    todo = [n for n in occ if n not in blanks]
    seen = set(todo)
    while todo:
        r, c = todo.pop()
        for n in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if n in blanks and n not in seen and open_border((r, c), n):
                seen.add(n)
                keep.add(n)
                todo.append(n)
    for n in blanks - keep:
        del occ[n]


def _merge_close(boxes: list, dist: float) -> list:
    """Diagonal cage bars cut a caged piece into two triangles (2026-11-12, level full of cages): two
    blobs a third of a cell apart made the lattice step 34 px instead of 125. Boxes whose centres are
    closer than `dist` are one piece: replace them with their union."""
    out = []
    for b in boxes:
        cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
        for i, o in enumerate(out):
            if abs(o[0] + o[2] / 2 - cx) < dist and abs(o[1] + o[3] / 2 - cy) < dist:
                x, y = min(o[0], b[0]), min(o[1], b[1])
                out[i] = (x, y, max(o[0] + o[2], b[0] + b[2]) - x, max(o[1] + o[3], b[1] + b[3]) - y)
                break
        else:
            out.append(tuple(b))
    return out


def _lattice_step(pts: np.ndarray, pitch: float, side: float) -> float:
    def misfit(p: float) -> float:
        off = []
        for k in (0, 1):
            v = pts[:, k] - pts[0, k]
            off.append(np.abs(v / p - np.round(v / p)))
        return float(np.mean(np.concatenate(off)))
    if misfit(pitch) < 0.08:
        return pitch
    for p in (pitch / np.sqrt(2), pitch / np.sqrt(5), pitch / 2, pitch / 3):
        if p > side * 0.95 and misfit(p) < 0.08:
            return float(p)
    # mixed neighbour steps (1 and sqrt(2) cells, level 87 frame 64: median 128 for a 103 pitch):
    # scan the plausible range for the step that fits the pieces best
    cands = np.arange(side * 1.0, side * 1.6, 0.5)
    errs = [misfit(p) for p in cands]
    k = int(np.argmin(errs))
    return float(cands[k]) if errs[k] < 0.08 else pitch


def detect_grid(img: np.ndarray, cfg: Config) -> Grid | None:
    """Повертає Grid або None, якщо на кадрі немає ігрового поля."""
    x0, y0, x1, y1 = _roi(img, cfg.board_roi)
    hsv = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)

    # --- 1. решітка за кольоровими фігурками ---
    mask = cv2.inRange(hsv, (0, cfg.s_min, cfg.v_min), (180, 255, 255))
    # желе (H 6-17) склеює сусідні фігурки в один блоб — прибираємо його з маски
    mask[cv2.inRange(hsv[:, :, 0], 6, 17) > 0] = 0
    # cage bars (light green, hue 36-60; Android green pieces are 66-77) make blobs on the cell
    # borders and pull the lattice half a cell off (cage level 2026-11-12)
    bgr0 = img[y0:y1, x0:x1]
    bg0 = np.median(np.concatenate([bgr0[:, :6].reshape(-1, 3), bgr0[:, -6:].reshape(-1, 3)]), axis=0)
    if bg0.min() > LIGHT_BG:                         # Android (light) theme only: the iPhone dark
        mask[cv2.inRange(hsv[:, :, 0], 36, 60) > 0] = 0   # theme has other cages and greens
    min_px = cfg.min_px_frac * img.shape[1]
    # the opening scales with the piece size: on portal levels the red island outline and the
    # portal glow are thick enough to survive a 5x5 opening and glue all pieces into one blob
    k = max(5, int(min_px * 0.2))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = [cv2.boundingRect(c) for c in cnts]
    boxes = [b for b in boxes if 0.75 < b[2] / b[3] < 1.33 and min(b[2], b[3]) >= min_px]
    if len(boxes) < cfg.min_cells:
        return None
    side = float(np.median([max(b[2], b[3]) for b in boxes]))
    boxes = [b for b in boxes if 0.75 * side < max(b[2], b[3]) < 1.25 * side]
    boxes = _merge_close(boxes, 0.5 * side)
    if len(boxes) < cfg.min_cells:
        return None
    pts = np.array([(x + bw / 2, y + bh / 2) for x, y, bw, bh in boxes])
    d = np.linalg.norm(pts[:, None] - pts[None], axis=2)
    np.fill_diagonal(d, np.inf)
    pitch = float(np.median(d.min(axis=1)))
    # checkerboard levels (cones on jelly between green pieces): jelly is masked out, so the
    # nearest piece is diagonal and the step looks sqrt(2) too big
    nn = pts[d.argmin(axis=1)] - pts
    diag = (np.abs(nn[:, 0]) > 0.4 * pitch) & (np.abs(nn[:, 1]) > 0.4 * pitch)
    if diag.mean() > 0.5:
        pitch /= np.sqrt(2)
    # sparse boards (white tiles everywhere, 2026-11-13: nearest pieces 2 cells or a knight's move
    # apart): the nearest-neighbour step is a multiple of the pitch; take the largest candidate
    # that puts every piece on the lattice
    pitch = _lattice_step(pts, pitch, side)
    if not side * 0.95 < pitch < side * 1.8:
        return None
    ox, oy, pitch = _fit_lattice(pts, pitch)

    # --- 2. які вузли решітки належать полю ---
    h, w = hsv.shape[:2]
    bgr = img[y0:y1, x0:x1]
    bg = np.median(np.concatenate([bgr[:, :6].reshape(-1, 3), bgr[:, -6:].reshape(-1, 3)]), axis=0)
    light = bool(bg.min() > LIGHT_BG)
    notbg = _inside_outline(bgr, bg) if light else (hsv[:, :, 2] > cfg.bg_v_max).astype(np.uint8)
    half = int(pitch * 0.3)
    c_lo = int(np.ceil((pitch / 2 - ox) / pitch)); c_hi = int(np.floor((w - pitch / 2 - ox) / pitch))
    r_lo = int(np.ceil((pitch / 2 - oy) / pitch)); r_hi = int(np.floor((h - pitch / 2 - oy) / pitch))
    occ = {}
    for r in range(r_lo, r_hi + 1):
        for c in range(c_lo, c_hi + 1):
            cx, cy = int(ox + c * pitch), int(oy + r * pitch)
            patch = notbg[cy - half:cy + half, cx - half:cx + half]
            if patch.size and patch.mean() > 0.5:
                occ[(r, c)] = True
    if light:
        _drop_holes(occ, bgr, hsv, bg, ox, oy, pitch)
    if len(occ) < cfg.min_cells:
        return None
    rs = [r for r, _ in occ]; cs = [c for _, c in occ]
    r0, c0 = min(rs), min(cs)
    present = [[(r, c) in occ for c in range(c0, max(cs) + 1)] for r in range(r0, max(rs) + 1)]
    return Grid(ox=x0 + ox + c0 * pitch, oy=y0 + oy + r0 * pitch, pitch=pitch, present=present, light=light)
