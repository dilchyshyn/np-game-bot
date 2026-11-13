"""Bot run logs: simulated vs real goal progress of every move the bot made.

    python -m tools.logcheck debug/run_*                 # summary + worst moves
    python -m tools.logcheck debug/run_20261113_* --show 20

For each logged move ("Хід N: (r, c) → (r, c)") the frame it was decided on (debug/run_*/NNNN.png)
is recognised again with the current code, the move is simulated, and the goal units it should
score are compared with the drop of the goal badges on the next decision frame of the same level.
Refills from above are unknown to the simulator, so getting MORE than simulated is normal (lucky
cascades); getting LESS means the simulator or the recognition was wrong — those moves are listed.
A "this move finishes the level" claim followed by another move on the same level is listed too.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2

from bot.classify import classify_cells
from bot.config import load_config
from bot.digits import read_counter
from bot.goal import read_goal
from bot.grid import detect_grid
from bot.screen import is_timed
from bot import solver

MOVE = re.compile(r"\[(\d{4})\] Хід \d+: \((\d+), (\d+)\) → \((\d+), (\d+)\)")


def moves_of(run: Path) -> list[tuple[int, tuple, tuple, bool]]:
    out = []
    log = run / "log.txt"
    if not log.exists():
        return out
    for line in log.read_text(encoding="utf-8").splitlines():
        m = MOVE.search(line)
        if m:
            step, r1, c1, r2, c2 = map(int, m.groups())
            out.append((step, (r1, c1), (r2, c2), "завершує рівень" in line))
    return out


def recognise(path: Path, cfg):
    img = cv2.imread(str(path))
    if img is None:
        return None
    g = detect_grid(img, cfg)
    if g is None:
        return None
    s = classify_cells(img, g, cfg)
    goal = read_goal(img, cfg)
    timed = is_timed(img)
    return s, goal, read_counter(img, timed), (g.rows, g.cols, tuple(map(tuple, g.present)))


def check(runs: list[Path], show: int) -> None:
    cfg = load_config()
    rows = []                      # (shortfall, run, step, move, predicted, actual, note)
    n = under = over = exact = claims = false_claims = 0
    for run in runs:
        mv = moves_of(run)
        for i, (step, a, b, claimed) in enumerate(mv):
            cur = recognise(run / f"{step:04d}.png", cfg)
            if cur is None or i + 1 >= len(mv):
                continue
            nstep = mv[i + 1][0]
            nxt = recognise(run / f"{nstep:04d}.png", cfg)
            if nxt is None:
                continue
            s, goal, left, sig = cur
            s2, goal2, left2, sig2 = nxt
            same_level = (sig == sig2 and set(goal.left) >= set(goal2.left)
                          and (left is None or left2 is None or left2 < left)
                          and all(goal2.left[k] <= goal.left.get(k, 0) for k in goal2.left))
            if claimed:
                claims += 1
                if same_level and goal2.left:
                    false_claims += 1
                    rows.append((999, run.name, step, (a, b), "wins", goal2.left, "хибне «завершує рівень»"))
            if not same_level or not goal.left:
                continue
            solver.reconcile_jelly(s, goal)
            solver.reconcile_ice(s, goal)
            solver._GOAL = goal
            res = solver.simulate(s, a, b)
            if res is None:
                rows.append((500, run.name, step, (a, b), "-", "-", "симулятор вважає хід неможливим"))
                continue
            pred = goal.after(res[1]).left
            n += 1
            short = 0
            for k, v in goal.left.items():
                p = v - pred.get(k, 0)                     # units the simulator expects
                r = v - goal2.left.get(k, 0)               # units the game gave
                short = max(short, p - r)
            if short > 0:
                under += 1
                rows.append((short, run.name, step, (a, b), dict(pred), dict(goal2.left),
                             f"симулятор чекав на {short} од. більше"))
            elif any(goal2.left.get(k, 0) < pred.get(k, 0) for k in goal.left):
                over += 1
            else:
                exact += 1
    print(f"ходів перевірено: {n}; як передбачено: {exact}, більше (каскади згори): {over}, "
          f"МЕНШЕ передбаченого: {under}")
    print(f"заяв «завершує рівень»: {claims}, з них хибних: {false_claims}")
    for row in sorted(rows, key=lambda r: -r[0])[:show]:
        _, run, step, (a, b), pred, act, note = row
        print(f"  {run}/{step:04d}.png  {a}→{b}  {note}; передбачено лишиться {pred}, насправді {act}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--show", type=int, default=15)
    args = ap.parse_args()
    check([r for r in args.runs if r.is_dir()], args.show)


if __name__ == "__main__":
    main()
