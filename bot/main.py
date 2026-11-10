"""Ігровий цикл.

    python -m bot.main --dry-run            # лише підказки: хід у консолі + debug/latest.png, свайпаєш сам
    python -m bot.main --max-moves 3        # бот сам робить 3 ходи й зупиняється
    python -m bot.main --target red,ice     # задати ціль вручну, якщо з екрана читається неправильно
"""
from __future__ import annotations

import argparse
import time

import cv2

from tools.overlay import draw

from .classify import classify_cells
from .config import ROOT, load_config
from .device import frame_diff, screenshot, swipe, wait_stable
from .goal import describe, parse_targets, read_goal
from .grid import detect_grid
from .solver import best_move


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="не свайпати, лише показувати хід")
    ap.add_argument("--target", default="", help="ціль рівня через кому: red,yellow,green,blue,purple,ice,jelly,blocks")
    ap.add_argument("--max-moves", type=int, default=0, help="зупинитися після N ходів (0 = без ліміту)")
    ap.add_argument("--depth", type=int, default=0, help="глибина перебору (за замовчуванням з конфігу)")
    args = ap.parse_args()

    cfg = load_config()
    depth = args.depth or cfg.depth
    fixed_goal = parse_targets(args.target) if args.target else None
    debug = ROOT / "debug"
    debug.mkdir(exist_ok=True)

    moves_done = 0
    last_key, rejected = None, set()     # ходи, які гра не прийняла на поточному полі
    last_goal = None
    while True:
        frame = wait_stable(cfg)
        grid = detect_grid(frame, cfg)
        if grid is None:
            print("Поле не знайдено (меню/підказка/анімація) — чекаю…")
            time.sleep(1.5)
            continue
        state = classify_cells(frame, grid, cfg)
        goal = fixed_goal or read_goal(frame, cfg)
        if describe(goal) != last_goal:
            last_goal = describe(goal)
            print(f"Ціль: {last_goal}")
        if state.key() != last_key:
            last_key, rejected = state.key(), set()

        move = best_move(state, goal, depth, cfg.beam, exclude=rejected)
        cv2.imwrite(str(debug / "latest.png"), draw(frame, grid, state, move))
        if move is None:
            print("Ходів немає — чекаю…")
            time.sleep(2)
            continue
        ev = move.events
        print(f"Хід {moves_done + 1}: {move.a} → {move.b}  оцінка {move.score:.0f} "
              f"(згорить {ev.cleared}, лід {ev.ice}, желе {ev.jelly}, удари по блоках {ev.hits})")

        if args.dry_run:
            while frame_diff(frame, screenshot(cfg)) < cfg.stable_diff:   # чекаємо на хід гравця
                time.sleep(0.3)
            moves_done += 1
        else:
            swipe(cfg, grid.center(*move.a), grid.center(*move.b))
            time.sleep(0.5)
            after = wait_stable(cfg)
            g2 = detect_grid(after, cfg)
            if g2 is not None and classify_cells(after, g2, cfg).key() == state.key():
                # поле не змінилося: гра відхилила свайп (хід не витрачено) — більше його не пробуємо
                rejected.add((move.a, move.b))
                print("  гра не прийняла цей хід — пробую наступний")
                if len(rejected) >= 5:
                    raise SystemExit("5 відхилених ходів поспіль — розпізнавання хибне, зупиняюсь. "
                                     "Глянь debug/latest.png.")
                continue
            moves_done += 1
        if args.max_moves and moves_done >= args.max_moves:
            print("Досягнуто ліміту ходів.")
            return


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nЗупинено.")
