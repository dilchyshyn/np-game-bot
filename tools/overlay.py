"""Перевірка розпізнавання на збережених кадрах: малює сітку, класи, шари та обраний хід.

    python -m tools.overlay samples/<сесія>/*.png      → debug/<ім'я>.png

Позначки: рамка кольору фігурки; I — лід, C — ґрати, J — желе; #N — блокер міцності N;
S — спецфігурка; порожня клітинка поля — сірий квадрат.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

from bot.classify import classify_cells
from bot.config import ROOT, load_config
from bot.goal import describe, read_goal
from bot.grid import Grid, detect_grid
from bot.solver import (BALL, BLOCK, BOMB, CAGE, CONE, EMPTY, ICE, ITEM, PROP, ROCKET_H, ROCKET_V, Move, State,
                        best_move, is_special)

KIND = {ROCKET_H: "RH", ROCKET_V: "RV", PROP: "PR", BOMB: "BM", BALL: "CB"}
BGR = [(60, 60, 255), (0, 220, 255), (60, 200, 60), (255, 120, 40), (220, 60, 220)]


def draw(img: np.ndarray, grid: Grid, s: State, move: Move | None) -> np.ndarray:
    out = img.copy()
    half = int(grid.pitch * 0.46)
    fs = grid.pitch / 140
    for r in range(s.R):
        for c in range(s.C):
            v = s.t[r][c]
            if v is None:
                continue
            x, y = grid.center(r, c)
            if v == EMPTY:
                color, label = (128, 128, 128), ""
            elif v == BLOCK:
                color, label = (0, 0, 0), f"#{s.hp[r][c]}" + ("i" if (r, c) in s.iceblocks else "")
            elif is_special(v):
                color, label = (255, 255, 255), KIND.get(v, "S?")
            elif v == ITEM:
                color, label = (0, 0, 255), "N"
            elif v == CONE:
                color, label = (0, 128, 255), "A"
            else:
                color, label = BGR[v], ""
            label += "I" * bool(s.ov[r][c] & ICE) + "C" * bool(s.ov[r][c] & CAGE) + "J" * s.jelly[r][c]
            cv2.rectangle(out, (x - half, y - half), (x + half, y + half), (0, 0, 0), 6)
            cv2.rectangle(out, (x - half, y - half), (x + half, y + half), color, 3)
            if label:
                org = (x - half + 5, y + half - 7)
                cv2.putText(out, label, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 5)
                cv2.putText(out, label, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 2)
    if move and move.a == move.b:                      # tap on a special
        cv2.circle(out, grid.center(*move.a), int(grid.pitch * 0.42), (255, 255, 255), 14)
        cv2.circle(out, grid.center(*move.a), int(grid.pitch * 0.42), (0, 0, 255), 7)
    elif move:
        cv2.arrowedLine(out, grid.center(*move.a), grid.center(*move.b), (255, 255, 255), 14, tipLength=0.35)
        cv2.arrowedLine(out, grid.center(*move.a), grid.center(*move.b), (0, 0, 255), 7, tipLength=0.35)
    return out


def draw_glove(img: np.ndarray, grid: Grid, s: State, glove: str, cell, button_xy) -> np.ndarray:
    """Hint for a glove: a yellow ring on its button, the hit cells framed, an arrow button -> cell."""
    out = draw(img, grid, s, None)
    r, c = cell
    cells = {"hook": [(r, k) for k in range(s.C)], "uppercut": [(k, c) for k in range(s.R)],
             "jab": [(r, c)]}[glove]
    half = int(grid.pitch * 0.5)
    for rr, cc in cells:
        if s.t[rr][cc] is None:
            continue
        x, y = grid.center(rr, cc)
        cv2.rectangle(out, (x - half, y - half), (x + half, y + half), (0, 230, 255), 8)
    for col, wdt in (((255, 255, 255), 16), ((0, 230, 255), 9)):
        cv2.circle(out, button_xy, int(grid.pitch * 0.75), col, wdt)
        cv2.arrowedLine(out, button_xy, grid.center(r, c), col, wdt, tipLength=0.08)
    cv2.circle(out, grid.center(r, c), int(grid.pitch * 0.42), (0, 0, 255), 9)
    return out


def main() -> None:
    cfg = load_config()
    out_dir = ROOT / "debug"
    out_dir.mkdir(exist_ok=True)
    for path in map(Path, sys.argv[1:]):
        img = cv2.imread(str(path))
        if img is None:
            print(f"{path.name}: не читається")
            continue
        grid = detect_grid(img, cfg)
        if grid is None:
            print(f"{path.name}: поле не знайдено")
            continue
        state = classify_cells(img, grid, cfg)
        goal = read_goal(img, cfg)
        move = best_move(state, goal, cfg.depth, cfg.beam)
        cv2.imwrite(str(out_dir / path.name), draw(img, grid, state, move))
        print(f"{path.name}: {grid.rows}x{grid.cols}, крок {grid.pitch:.0f}px, ціль: {describe(goal)}, "
              f"хід {f'{move.a}->{move.b} ({move.score:.0f})' if move else 'немає'}")


if __name__ == "__main__":
    main()
