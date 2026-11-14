"""Ціль рівня: з командного рядка (--target) або з іконок на панелі «Цілі».

Іконки цілей — це ті самі об'єкти, що й на полі (фігурка кольору, брила льоду, желе),
тому впізнаємо їх за відтінком, без OCR. The number in each icon's periwinkle badge (units still
to collect) is read with digit templates `data/badge_digits.png` (cut from 2928 badge glyphs of the
recordings, ten clean clusters) and stored in `Goal.left` under the goal's name.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .classify import ICE_BODY, JELLY, PIECE_HUES, Feat
from .config import Config
from .grid import _roi
from .solver import COLORS, Goal


# counter badge on a goal icon (periwinkle circle): HSV low/high, measured on Android frames
BADGE = ((112, 95, 190), (117, 160, 255))
# "done" badge: flat green circle with a white tick, badge-sized (a green piece icon is larger and shaded)
CHECK = ((68, 95, 165), (77, 200, 195))   # Redmi Note 8: tick hue 75, S 186-196
# the NP-logo item icon is several small red arrows on a white card, each smaller than a piece icon
LOGO_PARTS = 3


_BADGE_DIGITS = None


def _badge_templates() -> np.ndarray:
    global _BADGE_DIGITS
    if _BADGE_DIGITS is None:
        strip = cv2.imread(str(Path(__file__).with_name("data") / "badge_digits.png"), cv2.IMREAD_GRAYSCALE)
        _BADGE_DIGITS = np.stack([strip[:, d * 16:(d + 1) * 16] for d in range(10)]).astype(np.float32) / 255
    return _BADGE_DIGITS


def read_badges(hsv: np.ndarray) -> list[tuple[float, float, int | None]]:
    """Counter badges in the goal panel crop → (centre x, centre y, number or None if unreadable)."""
    m = cv2.morphologyEx(cv2.inRange(hsv, *BADGE), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab0, st, _ = cv2.connectedComponentsWithStats(m, 8)
    out = []
    t = _badge_templates()
    for i in range(1, n):
        x, y, w, h, _ = st[i]
        if w < 20 or h < 20 or abs(w - h) > 0.35 * max(w, h):
            continue
        # three-digit numbers fill the circle: the outer glyphs cut the badge outline and touch the
        # white panel behind it, so keep only white inside the badge's enclosing circle
        (ccx, ccy), _ = cv2.minEnclosingCircle(np.argwhere(lab0 == i)[:, ::-1].astype(np.float32))
        r = max(w, h) / 2                               # the enclosing circle overshoots a ragged blob
        ccy = y + h / 2                                 # digits never reach the top/bottom of the circle
        x, y = int(ccx - r), int(ccy - r)
        w = h = int(2 * r) + 1
        x0, y0 = max(x, 0), max(y, 0)
        crop = hsv[y0:y + h, x0:x + w]
        disk = np.zeros(crop.shape[:2], np.uint8)
        cv2.circle(disk, (round(ccx - x0), round(ccy - y0)), max(int(r) - 1, 1), 1, -1)
        white = ((crop[..., 1] < 70) & (crop[..., 2] > 200) & (disk > 0)).astype(np.uint8)
        x, y = x0, y0
        k, lab, st2, _ = cv2.connectedComponentsWithStats(white, 8)
        glyphs = []
        for j in range(1, k):
            gx, gy, gw, gh, ga = st2[j]
            if not 0.3 * h <= gh <= 0.8 * h or ga < 8 or gw > 0.6 * w:
                continue
            g = (lab[gy:gy + gh, gx:gx + gw] == j).astype(np.uint8) * 255
            ys, xs = np.nonzero(lab == j)                   # clipped by the circle: matched less strictly
            cut = bool((np.hypot(xs - (ccx - x0), ys - (ccy - y0)) > r - 3).any())
            vs = [g]
            full = round(0.34 * h)                      # width of a wide digit (2-9, 0)
            if cut and gw < full:                       # also try it padded back to full width on the cut side
                pad = np.zeros((gh, full), np.uint8)
                if gx + gw / 2 > ccx - x0:
                    pad[:, :gw] = g
                else:
                    pad[:, full - gw:] = g
                vs.append(pad)
            glyphs.append((gx, cut, [cv2.resize(v, (16, 24), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
                                     for v in vs]))
        digits = ""
        for _, cut, vs in sorted(glyphs, key=lambda q: q[0]):
            d = np.min([np.abs(t - g).mean(axis=(1, 2)) for g in vs], axis=0)
            kk = int(np.argmin(d))
            second = np.partition(d, 1)[1]
            if d[kk] > 0.15 and not (cut and d[kk] < 0.25 and second - d[kk] > 0.12):
                digits = ""
                break
            digits += str(kk)
        out.append((x + w / 2, y + h / 2, int(digits) if digits else None))
    return out


def find_checks(hsv: np.ndarray, max_side: float) -> list[tuple[int, int, int, int]]:
    """Green "goal done" badges in the goal panel crop → bounding boxes."""
    m = cv2.morphologyEx(cv2.inRange(hsv, *CHECK), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(m, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if not (20 <= min(w, h) and max(w, h) <= max_side) or abs(w - h) > 0.35 * max(w, h):
            continue
        crop = hsv[y:y + h, x:x + w]
        tick = ((crop[..., 1] < 70) & (crop[..., 2] > 200)).mean()
        if area > 0.5 * w * h and tick > 0.03:
            out.append((int(x), int(y), int(w), int(h)))
    return out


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
    checks = find_checks(hsv, 0.06 * img.shape[1])
    for x, y, w, h in checks:                           # nor is a "done" tick
        mask[max(y - 2, 0):y + h + 2, max(x - 2, 0):x + w + 2] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    goal = Goal()
    min_side = 0.03 * img.shape[1]
    logo_parts = 0
    icons = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if min(w, h) < min_side:
            # 0.2: two item cards side by side are drawn smaller (logo parts 8-14 px on 1220 px, 2026-11-12)
            if min(w, h) > min_side * 0.2 and Feat(hsv[y:y + h, x:x + w], cfg).frac(PIECE_HUES[0]) > 0.4:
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
            icons.append((x, y, w, h, COLORS[idx]))
        else:
            setattr(goal, kind, True)
            icons.append((x, y, w, h, kind))
    if logo_parts >= LOGO_PARTS and not goal.known():
        goal.drop = True
    # white bubble tile icon (goal: break the white tiles): grey shading on the white panel; the NP item
    # card has only thin grey strips, far smaller
    grey = ((hsv[..., 1] < 25) & (hsv[..., 2] > 150) & (hsv[..., 2] < 232)).astype(np.uint8)
    grey = cv2.morphologyEx(grey, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(grey, 8)
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if min(w, h) > 3 * min_side and area > 0.4 * w * h:
            goal.blocks = True
            icons.append((x, y, w, h, "blocks"))
    # a goal whose icon carries a green tick is done: drop it (it stays on screen)
    for x, y, w, h in checks:
        if not icons:
            if goal.drop:                               # NP item cards are not "icons": tick = item done
                goal.done.add("drop")
            continue
        bx, by = x + w / 2, y + h / 2
        i = min(range(len(icons)), key=lambda k: (icons[k][0] + icons[k][2] - bx) ** 2 + (icons[k][1] + icons[k][3] - by) ** 2)
        name = icons.pop(i)[4]
        if name in COLORS:
            goal.colors.discard(COLORS.index(name))
        else:
            setattr(goal, name, False)
        goal.done.add(name)
    # each badge sits on the lower right corner of its icon; several NP items have a badge each
    for bx, by, n in read_badges(hsv):
        if n is None:
            continue
        if icons:
            x, y, w, h, name = min(icons, key=lambda q: (q[0] + q[2] - bx) ** 2 + (q[1] + q[3] - by) ** 2)
            goal.left[name] = n
        elif goal.drop:
            goal.left["drop"] = goal.left.get("drop", 0) + n
    if "drop" in goal.done and "drop" not in goal.left:
        goal.drop = False                               # every item is ticked
    return goal
