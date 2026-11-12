"""Offline benchmark of move policies: play recorded boards forward with random refills.

python -m tools.bench FRAME.png [...] [--moves 6] [--seeds 3] [--budget 1.5]

Each start board (a stable frame of a level) is played `--moves` moves by the plain search
(`best_move`) and by the Monte Carlo search (`mc_best_move`). The "real game" fills new pieces
with random colours from a generator seeded per (board, seed), the same for both policies, so a
difference comes from the moves, not from luck alone. Score = goal units collected (capped by the
badge counts), a won board counts as all units it needed.
"""
from __future__ import annotations

import argparse
import random
import sys
import time
import zlib

import cv2

from bot import solver
from bot.classify import classify_cells
from bot.config import load_config
from bot.digits import read_counter
from bot.goal import read_goal
from bot.grid import detect_grid
from bot.solver import best_move, goal_units, mc_best_move, simulate


def play(s, goal, policy, moves: int, moves_left: int, seed: int, cfg) -> tuple[int, bool]:
    game = random.Random(seed)
    cols = solver._colours_on(s)
    got = 0
    for k in range(moves):
        m = policy(s, goal, moves_left - k)
        if m is None:
            break
        solver._REFILL = lambda: game.choice(cols)
        try:
            s, ev = simulate(s, m.a, m.b)
        finally:
            solver._REFILL = None
        got += goal_units(ev, goal)
        goal = goal.after(ev)
        if not goal.known():
            return got, True
    return got, False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frames", nargs="+")
    ap.add_argument("--moves", type=int, default=6)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--budget", type=float, default=1.5)
    ap.add_argument("--only", default="", help="policies to run, comma separated (plain,full,luck)")
    ap.add_argument("--depth", type=int, default=3)
    args = ap.parse_args()
    cfg = load_config()
    policies = {
        "plain": lambda s, g, left: best_move(s, g, args.depth, cfg.beam, moves_left=left),
        "full": lambda s, g, left: mc_best_move(s, g, args.depth, cfg.beam, moves_left=left,
                                                budget=args.budget, seed=7, mode="full"),
        "luck": lambda s, g, left: mc_best_move(s, g, args.depth, cfg.beam, moves_left=left,
                                                budget=args.budget, seed=7, mode="luck"),
    }
    if args.only:
        policies = {k: v for k, v in policies.items() if k in args.only.split(",")}
    total = {k: 0 for k in policies}
    wins = {k: 0 for k in policies}
    for f in args.frames:
        img = cv2.imread(f)
        grid = detect_grid(img, cfg) if img is not None else None
        if grid is None:
            print(f"{f}: немає поля, пропускаю")
            continue
        s = classify_cells(img, grid, cfg)
        goal = read_goal(img, cfg)
        if not goal.known():
            print(f"{f}: ціль не прочитано, пропускаю")
            continue
        left = read_counter(img, False) or 20
        row = []
        for seed in range(args.seeds):
            for name, pol in policies.items():
                t = time.monotonic()
                got, won = play(s, goal, pol, args.moves, left, zlib.crc32(f"{f}:{seed}".encode()), cfg)
                total[name] += got
                wins[name] += won
                row.append(f"{name} {got}{'W' if won else ''} ({time.monotonic() - t:.0f}s)")
        print(f"{f}: " + ", ".join(row), flush=True)
    print("Разом: " + ", ".join(f"{k} {total[k]} одиниць цілі, перемог {wins[k]}" for k in policies))


if __name__ == "__main__":
    sys.exit(main())
