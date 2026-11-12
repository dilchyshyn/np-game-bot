"""Live test of one glove booster (only with the user's go-ahead: gloves are scarce, per account).

    python -m tools.glove_test hook|jab|uppercut [--dry-run]

Takes a stable frame, picks the best cell for that glove (solver.best_glove limited to it), taps the
glove button and the cell through the same code as the bot, then reports: glove count before/after,
whether the board changed, the goal badge before/after and what the simulator expected.
"""
from __future__ import annotations

import argparse
import time

import cv2

from bot.boosters import GLOVES, NAMES, button, read_counts
from bot.classify import classify_cells
from bot.config import ROOT, load_config
from bot.device import swipe, wait_stable
from bot.goal import read_goal
from bot.grid import detect_grid
from bot.screen import classify_screen
from bot.solver import best_glove, glove_options, goal_units, reconcile_ice, reconcile_jelly
from tools.overlay import draw_glove


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("glove", choices=GLOVES)
    ap.add_argument("--dry-run", action="store_true", help="only show the plan, tap nothing")
    args = ap.parse_args()
    cfg = load_config()

    def state_of(img):
        g = detect_grid(img, cfg)
        return classify_cells(img, g, cfg).key() if g else None

    frame = wait_stable(cfg, state_of, strict=True)
    if frame is None or classify_screen(frame) != "game":
        raise SystemExit("Не екран рівня або поле рухається — нічого не роблю.")
    grid = detect_grid(frame, cfg)
    state = classify_cells(frame, grid, cfg)
    goal = read_goal(frame, cfg)
    reconcile_jelly(state, goal)
    reconcile_ice(state, goal)
    counts = read_counts(frame)
    n = counts.get(args.glove)
    print(f"Рукавиці: {counts}; ціль: {goal.left}")
    if not n:
        raise SystemExit(f"{NAMES[args.glove]}: немає (або не прочитано) — нічого не роблю.")
    plan = best_glove(state, goal, {args.glove: n})
    if plan is None:                         # no goal unit from it: still test it on the most useful cell
        opts = glove_options(state, goal, {args.glove: n})
        plan = max(opts, key=lambda o: o[3].value(goal)) if opts else None
    if plan is None:
        raise SystemExit("Нема куди застосувати.")
    glove, cell, _, ev = plan
    print(f"План: {NAMES[glove]} на клітинку {cell}; симулятор чекає {goal_units(ev, goal)} од. цілі "
          f"(лід {ev.ice}, желе {ev.jelly}, удари {ev.hits})")
    cv2.imwrite(str(ROOT / "debug" / "latest.png"),
                draw_glove(frame, grid, state, glove, cell, button(frame.shape, glove)))
    if args.dry_run:
        return
    swipe(cfg, button(frame.shape, glove), button(frame.shape, glove))      # tap the glove
    time.sleep(0.7)
    swipe(cfg, grid.center(*cell), grid.center(*cell))                       # tap the cell
    time.sleep(0.5)
    after = wait_stable(cfg, state_of, strict=True)
    if after is None:
        raise SystemExit("Поле не встоялося — перевір екран.")
    c2 = read_counts(after)
    g2 = read_goal(after, cfg)
    changed = state_of(after) != state.key()
    print(f"Після: рукавиці {c2}; ціль {g2.left}; поле змінилося: {'так' if changed else 'НІ'}")
    ok = c2.get(glove) == n - 1 and changed
    print("OK" if ok else "ЩОСЬ НЕ ТАК — глянь екран і debug/latest.png")


if __name__ == "__main__":
    main()
