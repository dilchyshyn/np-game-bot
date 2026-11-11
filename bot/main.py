"""Ігровий цикл.

    python -m bot.main --dry-run            # лише підказки: хід у консолі + debug/latest.png, свайпаєш сам
    python -m bot.main --max-moves 3        # бот сам робить 3 ходи й зупиняється
    python -m bot.main --target red,ice     # задати ціль вручну, якщо з екрана читається неправильно
    python -m bot.main --boosters           # дозволити рукавиці (лише в кінці рівня, коли інакше програш)
"""
from __future__ import annotations

import argparse
import time

import cv2

from tools.overlay import draw

from .classify import classify_cells
from .config import ROOT, load_config
from .device import screenshot, swipe, wait_stable
from .boosters import NAMES, button, read_counts
from .digits import read_counter
from .goal import describe, parse_targets, read_goal
from .grid import detect_grid
from .screen import classify_screen, is_timed
from .solver import best_glove, best_move, goal_units


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="не свайпати, лише показувати хід")
    ap.add_argument("--target", default="", help="ціль рівня через кому: red,yellow,green,blue,purple,ice,jelly,blocks")
    ap.add_argument("--max-moves", type=int, default=0, help="зупинитися після N ходів (0 = без ліміту)")
    ap.add_argument("--depth", type=int, default=0, help="глибина перебору (за замовчуванням з конфігу)")
    ap.add_argument("--timed-depth", type=int, default=0,
                    help="глибина на рівнях на час (0 = як --depth; пошук ≤0.5 с, скриншот довший)")
    ap.add_argument("--boosters", action="store_true",
                    help="дозволити рукавиці: їх мало і вони на акаунт, тож лише в кінці рівня, коли без них програш")
    ap.add_argument("--boost-moves", type=int, default=2, help="рукавиці — коли лишилось стільки ходів чи менше")
    ap.add_argument("--boost-seconds", type=int, default=10, help="те саме для рівнів на час, у секундах")
    args = ap.parse_args()

    cfg = load_config()
    depth = args.depth or cfg.depth
    timed_depth = args.timed_depth or depth
    fixed_goal = parse_targets(args.target) if args.target else None
    debug = ROOT / "debug"
    debug.mkdir(exist_ok=True)

    def state_of(img):
        g = detect_grid(img, cfg)
        return classify_cells(img, g, cfg).key() if g else None

    moves_done = 0
    last_goal = None
    last_screen = None
    last_timed = None
    while True:
        frame = wait_stable(cfg, state_of)
        screen = classify_screen(frame)
        if screen != "game":
            # never swipe on anything but a clean level screen; a dialog during a live run means
            # the level is over (lost) or needs a human decision, so the bot stops for good
            if screen == "popup" and not args.dry_run:
                raise SystemExit("Діалог поверх гри (рівень програно?) — зупиняюсь, нову спробу не починаю.")
            if screen != last_screen:
                print({"obscured": "Щось перекриває шапку гри (сповіщення/бульбашка чату) — чекаю…",
                       "popup": "Діалог поверх гри — чекаю…",
                       "menu": "Головне меню — чекаю, поки відкриєш рівень…"}.get(screen, "Не екран рівня — чекаю…"))
            last_screen = screen
            time.sleep(1.5)
            continue
        last_screen = screen
        grid = detect_grid(frame, cfg)
        if grid is None:
            print("Поле не знайдено (меню/підказка/анімація) — чекаю…")
            time.sleep(1.5)
            continue
        state = classify_cells(frame, grid, cfg)
        goal = fixed_goal or read_goal(frame, cfg)
        goal_s = describe(goal) + (f"  (лишилось: {', '.join(f'{k} {v}' for k, v in goal.left.items())})"
                                   if goal.left else "") + (f"  (виконано: {', '.join(sorted(goal.done))})"
                                                            if goal.done else "")
        if goal_s != last_goal:
            last_goal = goal_s
            print(f"Ціль: {goal_s}")
        timed = is_timed(frame)
        if timed != last_timed:
            last_timed = timed
            print("Рівень на час (глибина %d)." % timed_depth if timed else "Рівень на ходи (глибина %d)." % depth)
        move = best_move(state, goal, timed_depth if timed else depth, cfg.beam)
        cv2.imwrite(str(debug / "latest.png"), draw(frame, grid, state, move))
        if move is None:
            print("Ходів немає — чекаю…")
            time.sleep(2)
            continue
        ev = move.events
        left = read_counter(frame, timed)
        if args.boosters and use_glove(args, frame, grid, state, goal, move, left, timed, state_of):
            continue
        left_s = "" if left is None else (f"  [лишилось {left} с]" if timed else f"  [лишилось ходів: {left}]")
        print(f"Хід {moves_done + 1}: {move.a} → {move.b}  оцінка {move.score:.0f}{left_s} "
              f"(згорить {ev.cleared}, лід {ev.ice}, желе {ev.jelly}, удари по блоках {ev.hits})")

        if args.dry_run:
            while state_of(screenshot(cfg)) == state.key():   # чекаємо, поки гравець зробить хід
                time.sleep(0.3)
            moves_done += 1
        else:
            swipe(cfg, grid.center(*move.a), grid.center(*move.b))
            time.sleep(0.5)
            if state_of(wait_stable(cfg, state_of)) == state.key():
                # The game spends a move even on a swap that matches nothing (user, 2026-11-11),
                # so an unchanged board means recognition or the simulator is wrong: stop at once.
                raise SystemExit("Поле не змінилося після ходу — хід витрачено даремно, отже розпізнавання "
                                 "або симулятор помиляються. Зупиняюсь. Глянь debug/latest.png.")
            moves_done += 1
        if args.max_moves and moves_done >= args.max_moves:
            print("Досягнуто ліміту ходів.")
            return


def use_glove(args, frame, grid, state, goal, move, left, timed, state_of) -> bool:
    """End of a level the normal move can't finish: use the glove that gets the most goal units.
    Gloves are per account and scarce, so only when few moves/seconds are left and the best move
    falls short of what the goal still needs. Returns True if a glove was used (or suggested)."""
    if left is None or not goal.left:
        return False
    if left > (args.boost_seconds if timed else args.boost_moves):
        return False
    need = sum(goal.left.values())
    if goal_units(move.events, goal) >= need:
        return False                                   # the normal move finishes the level
    counts = read_counts(frame)
    pick = best_glove(state, goal, counts)
    if pick is None:
        return False
    glove, cell, ev = pick
    print(f"Рукавиця: {NAMES[glove]} на {cell}  (ціль +{goal_units(ev, goal)} з {need}; "
          f"лишилось рукавиць: {counts[glove]})")
    cfg = load_config()
    if args.dry_run:
        while state_of(screenshot(cfg)) == state.key():
            time.sleep(0.3)
        return True
    swipe(cfg, button(frame.shape, glove), button(frame.shape, glove))     # tap the glove
    time.sleep(0.7)
    swipe(cfg, grid.center(*cell), grid.center(*cell))                      # tap the cell
    time.sleep(0.5)
    after = wait_stable(cfg, state_of)
    if read_counts(after).get(glove) != counts[glove] - 1:
        raise SystemExit("Рукавицю не застосовано (лічильник не зменшився) — зупиняюсь. Глянь debug/latest.png.")
    return True


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nЗупинено.")
