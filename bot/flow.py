"""Flow direction of a level from the game's own hint wave.

On levels where pieces do not simply fall down (e.g. a snake: top rows run right, a passage runs
down, bottom rows run left to an exit), the game shows the direction as a wave: the cells grow a
little, one after another, along the flow (user, 2026-11-12; seen at the level start and again from
time to time while the board is idle). On `npgame_bot_20261112_021059.mp4` (85.6-88.3 s) the wave
crossed the 9x11 board in ~1.7 s, about 3-4 cells wide.

`arrival_times` finds, for every cell, when the wave reached it in a series of idle frames (the
recognised board unchanged); `flow_from_times` turns that into a direction per cell from the local
gradient of the arrival time. The bot screenshots ~2 frames a second, so arrival times are coarse
(the wave is seen in 3-4 positions); the local fit over a neighbourhood smooths that.
"""
from __future__ import annotations

import numpy as np

from .grid import Grid

PULSE = 0.08         # share of a cell's pixels changed vs the idle board to call the cell "pulsing"
MIN_WAVE = 6         # a frame is part of a wave if this many cells pulse (the move hint pulses 3)
DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def _cells(grid: Grid):
    return [(r, c) for r in range(grid.rows) for c in range(grid.cols) if grid.present[r][c]]


def pulsing(frames: list[np.ndarray], grid: Grid) -> np.ndarray:
    """hot[k, i]: cell i differs from the idle board (per-pixel median of the frames) on frame k."""
    cells = _cells(grid)
    h = int(grid.pitch * 0.6)
    stack = np.stack(frames).astype(np.int16)
    base = np.median(stack, axis=0).astype(np.int16)
    hot = np.zeros((len(frames), len(cells)), bool)
    for i, (r, c) in enumerate(cells):
        x, y = grid.center(r, c)
        ys, xs = slice(max(y - h, 0), y + h), slice(max(x - h, 0), x + h)
        d = (np.abs(stack[:, ys, xs] - base[ys, xs]).max(axis=3) > 40).mean(axis=(1, 2))
        hot[:, i] = d > PULSE
    return hot


def arrival_times(frames: list[np.ndarray], times: list[float], grid: Grid) -> dict | None:
    """Cell -> time the wave reached it (first wave in the frames), or None if no wave was seen.
    Cells that pulse outside the wave too (the game's move hint) are left out."""
    if len(frames) < 4:
        return None
    cells = _cells(grid)
    hot = pulsing(frames, grid)
    n = hot.sum(axis=1)
    # a wave lights a band of cells; the whole board changing at once is the level fading in or a blast
    wave = (n >= MIN_WAVE) & (n <= 0.6 * len(cells))
    if not wave.any():
        return None
    quiet = n < MIN_WAVE
    noisy = (hot & quiet[:, None]).any(axis=0)       # pulsing while no wave runs: the move hint
    runs, k = [], 0
    while k < len(frames):                           # the longest run of wave frames
        if wave[k]:
            j = k
            while j + 1 < len(frames) and wave[j + 1]:
                j += 1
            runs.append((j - k, k, j))
            k = j + 1
        else:
            k += 1
    _, k0, k1 = max(runs)
    out = {}
    for i, cell in enumerate(cells):
        if noisy[i]:
            continue
        ks = np.nonzero(hot[k0:k1 + 1, i])[0]
        if len(ks):
            out[cell] = times[k0 + int(ks[0])] + 0.5 * (times[k0 + int(ks[-1])] - times[k0 + int(ks[0])])
    return out if len(out) >= max(MIN_WAVE, len(cells) // 2) else None


def flow_from_times(T: dict, grid: Grid, radius: int = 1) -> dict:
    """Direction (dr, dc) per cell: the way the arrival time grows, from a least-squares plane over
    the cells within `radius` (cells without a time take the nearest fit). Snapped to 4 directions."""
    cells = _cells(grid)
    flow = {}
    for r, c in cells:
        pts = [(rr - r, cc - c, T[(rr, cc)]) for rr, cc in cells
               if (rr, cc) in T and abs(rr - r) <= radius and abs(cc - c) <= radius]
        if len(pts) < 3:
            continue
        a = np.array([(1.0, dr, dc) for dr, dc, _ in pts])
        b = np.array([t for _, _, t in pts])
        try:
            _, gr, gc = np.linalg.lstsq(a, b, rcond=None)[0]
        except np.linalg.LinAlgError:
            continue
        if abs(gr) < 1e-6 and abs(gc) < 1e-6:
            continue
        flow[(r, c)] = (int(np.sign(gr)), 0) if abs(gr) >= abs(gc) else (0, int(np.sign(gc)))
    # two cells flowing into each other: the edge of the fit (the wave fades at the exit). The one
    # that agrees less with its other neighbours takes the other's direction
    def agree(x):
        return sum(flow.get((x[0] + dr, x[1] + dc)) == flow[x] for dr, dc in DIRS)
    for _ in range(3):
        for x in list(flow):
            y = (x[0] + flow[x][0], x[1] + flow[x][1])
            if y in flow and (y[0] + flow[y][0], y[1] + flow[y][1]) == x:
                if agree(x) <= agree(y):
                    flow[x] = flow[y]
                else:
                    flow[y] = flow[x]
    # leaving the board is only possible where the wave ends (the exit); a cell mid-wave pointing off
    # the board turns to the neighbour the wave reached latest
    if T:
        late = np.quantile(list(T.values()), 0.7)
        inside = set(cells)
        for x in list(flow):
            y = (x[0] + flow[x][0], x[1] + flow[x][1])
            if y in inside or x not in T or T[x] >= late:
                continue
            nxt = [(T[n], d) for d in DIRS for n in [(x[0] + d[0], x[1] + d[1])]
                   if n in T and T[n] >= T[x] and n in flow                 # (crashed: n timed, no fit)
                   and (n[0] + flow[n][0], n[1] + flow[n][1]) != x]
            if nxt:
                flow[x] = max(nxt)[1]
    for cell in cells:                                   # fill gaps from the nearest known cell
        if cell not in flow and flow:
            near = min(flow, key=lambda x: abs(x[0] - cell[0]) + abs(x[1] - cell[1]))
            flow[cell] = flow[near]
    return flow


def detect_flow(frames: list[np.ndarray], times: list[float], grid: Grid) -> dict | None:
    """Flow field for the solver (`State.flow`), or None: no wave seen, or it runs straight down
    (an ordinary level: the plain column gravity, with portals, stays in charge)."""
    T = arrival_times(frames, times, grid)
    if T is None:
        return None
    flow = flow_from_times(T, grid)
    if not flow or sum(d != (1, 0) for d in flow.values()) < 0.2 * len(flow):
        return None
    if not plausible(flow):
        return None
    return flow


def plausible(flow: dict) -> bool:
    """A real flow is a few straight runs: pieces never go up, and each row runs one way. On a crate
    level (2026-11-12) the bot's own cascades in the frame ring gave a map with arrows every way."""
    if any(d == (-1, 0) for d in flow.values()):
        return False
    rows: dict = {}
    for (r, _), d in flow.items():
        if d[0] == 0:
            rows.setdefault(r, []).append(d[1])
    return all(max(v.count(1), v.count(-1)) >= 0.8 * len(v) for v in rows.values())


def scaled(grid: Grid, f: float) -> Grid:
    """The grid on frames scaled by `f` (the fast stream is half size)."""
    return Grid(grid.ox * f, grid.oy * f, grid.pitch * f, grid.present, grid.light)


def describe(flow: dict, grid: Grid) -> str:
    arrows = {(1, 0): "↓", (-1, 0): "↑", (0, 1): "→", (0, -1): "←"}
    return "\n".join("".join(arrows.get(flow.get((r, c)), " ") if grid.present[r][c] else "."
                             for c in range(grid.cols)) for r in range(grid.rows))
