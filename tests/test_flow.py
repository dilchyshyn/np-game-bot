"""Flow direction from the hint wave (synthetic frames: a band of bright cells moving along a path)."""
import numpy as np

from bot.flow import detect_flow
from bot.grid import Grid


def _frames(grid, order, steps=40, band=3):
    """Cells light up in `order` (a list of cells), a band of `band` cells at a time."""
    h, w = 40 + int(grid.pitch) * (grid.rows + 1), 40 + int(grid.pitch) * (grid.cols + 1)
    base = np.full((h, w, 3), 90, np.uint8)
    frames, times = [base.copy() for _ in range(5)], [i * 0.05 for i in range(5)]
    for k in range(steps):
        f = base.copy()
        pos = k * len(order) / steps
        for i, (r, c) in enumerate(order):
            if pos - band < i <= pos:
                x, y = grid.center(r, c)
                a = int(grid.pitch * 0.45)
                f[y - a:y + a, x - a:x + a] = 230
        frames.append(f)
        times.append(0.25 + k * 0.05)
    for i in range(10):
        frames.append(base.copy())
        times.append(times[-1] + 0.05)
    return frames, times


def _grid(rows, cols, present=None):
    return Grid(40.0, 40.0, 30.0, present or [[True] * cols for _ in range(rows)])


def test_snake_wave_gives_right_down_left():
    g = _grid(5, 6, [[True] * 6, [True] * 6, [False] * 5 + [True], [True] * 6, [True] * 6])
    # the wave sweeps columns: top rows left->right, the passage down, bottom rows right->left
    order = [(r, c) for c in range(6) for r in (0, 1)] + [(2, 5)] + [(r, c) for c in range(5, -1, -1) for r in (3, 4)]
    flow = detect_flow(*_frames(g, order, steps=60, band=7), g)   # band ~ 3 columns x 2 rows
    assert flow is not None
    assert flow[(0, 1)] == (0, 1) and flow[(1, 2)] == (0, 1)          # top: right
    assert flow[(2, 5)] == (1, 0)                                     # passage: down
    assert flow[(3, 3)] == (0, -1) and flow[(4, 1)] == (0, -1)        # bottom: left
    assert flow[(4, 0)] == (0, -1)                                    # the exit leaves the board


def test_top_down_wave_is_an_ordinary_level():
    g = _grid(6, 5)
    order = [(r, c) for r in range(6) for c in range(5)]
    assert detect_flow(*_frames(g, order, steps=40, band=8), g) is None


def test_chaotic_map_is_not_a_flow():
    # crate level 2026-11-12: the bot's own cascades gave this map (rows mixed, arrows up)
    from bot.flow import plausible
    rows = ["←←←←←↓←", "←←←↑↑←←", "↑↑↑↑↑↑↑", "↑↑↑←←←↓"]
    d = {"←": (0, -1), "→": (0, 1), "↓": (1, 0), "↑": (-1, 0)}
    flow = {(r, c): d[ch] for r, row in enumerate(rows) for c, ch in enumerate(row)}
    assert not plausible(flow)
    snake = {(0, c): (0, 1) for c in range(6)} | {(0, 6): (1, 0)} | {(1, c): (0, -1) for c in range(1, 7)}
    assert plausible(snake)
