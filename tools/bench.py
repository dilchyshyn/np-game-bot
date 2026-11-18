"""Offline benchmark of move policies: play recorded boards forward with random refills.

python -m tools.bench FRAME.png [...] [--moves 6] [--seeds 3] [--budget 1.5]
python -m tools.bench FRAME.png [...] --compare                # legacy vs adaptive full report

Each start board (a stable frame of a level) is played `--moves` moves by the selected policies.
The "real game" fills new pieces with random colours from a generator seeded per (board, seed),
the same for all policies, so a difference comes from the moves and booster policy, not from luck.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import random
import sys
import time
import zlib

import cv2

from bot import solver
from bot.boosters import read_counts
from bot.classify import classify_cells
from bot.config import load_config
from bot.digits import read_counter
from bot.experience import ExperienceStore
from bot.goal import read_goal
from bot.grid import detect_grid
from bot.learning import compare_states
from bot.score import DEFAULT_WEIGHTS, STRATEGIC_WEIGHTS
from bot.search import GLOBAL_TT, LAST_STATS
from bot.solver import (
    apply_glove,
    best_glove,
    best_move,
    glove_plan,
    goal_units,
    mc_best_move,
    reconcile_ice,
    reconcile_jelly,
    simulate,
)
from bot.strategy import BoosterCostModel, evaluate_booster_decision


@dataclass
class PolicyMetrics:
    name: str
    runs: int = 0
    wins: int = 0
    total_goal_units: int = 0
    regular_moves: int = 0
    analysis_time_s: float = 0.0
    step_time_s: float = 0.0
    candidates_evaluated: int = 0
    tt_hits: int = 0
    boosters_by_type: dict[str, int] = field(default_factory=lambda: {"hook": 0, "jab": 0, "uppercut": 0})
    suppressed_boosters: int = 0
    cell_matches: int = 0
    cell_totals: int = 0
    goal_errors: list[int] = field(default_factory=list)

    @property
    def total_boosters(self) -> int:
        return sum(self.boosters_by_type.values())

    @property
    def avg_analysis_ms(self) -> float:
        return 1000.0 * self.analysis_time_s / max(self.regular_moves, 1)

    @property
    def avg_step_ms(self) -> float:
        return 1000.0 * self.step_time_s / max(self.regular_moves, 1)

    @property
    def avg_candidates(self) -> float:
        return self.candidates_evaluated / max(self.regular_moves, 1)

    @property
    def avg_moves_per_level(self) -> float:
        return self.regular_moves / max(self.runs, 1)

    @property
    def completion_rate(self) -> float:
        return self.wins / max(self.runs, 1)

    @property
    def prediction_accuracy(self) -> float:
        return self.cell_matches / max(self.cell_totals, 1)

    @property
    def avg_goal_error(self) -> float:
        return sum(self.goal_errors) / max(len(self.goal_errors), 1)


def play(s, goal, policy, moves: int, moves_left: int, seed: int, cfg) -> tuple[int, bool]:
    game = random.Random(seed)
    cols = solver._colours_on(s)
    got = 0
    for k in range(moves):
        m = policy(s, goal, moves_left - k)
        if m is None:
            break
        s_real, ev_real = simulate(s, m.a, m.b, goal=goal, refill=lambda: game.choice(cols))
        got += goal_units(ev_real, goal)
        goal = goal.after(ev_real)
        s = s_real
        if not goal.known():
            return got, True
    return got, False


def _legacy_glove_choice(s, goal, counts: dict[str, int], m, left: int, stuck: int) -> tuple[str, tuple[int, int]] | None:
    """Reproduce the original pre-upgrade glove heuristic for objective comparison."""
    if left < 1 or (m is not None and m.wins):
        return None
    if stuck >= 3:
        g = best_glove(s, goal, counts)
        if g and goal_units(g[3], goal) >= 4:
            return g[0], g[1]
    if left <= 3:
        plan = glove_plan(s, goal, counts, moves_left=left, width=6)
        if plan:
            return plan[0]
    return None


def play_detailed(
    s,
    goal,
    mode: str,
    moves: int,
    moves_left: int,
    seed: int,
    cfg,
    counts: dict[str, int],
    metrics: PolicyMetrics,
    weights=None,
) -> tuple[int, bool]:
    """Run one scenario collecting all 9 performance, prediction, and booster metrics."""
    game = random.Random(seed)
    cols = solver._colours_on(s)
    avail = {k: max(0, v or 0) for k, v in counts.items()}
    cost_model = BoosterCostModel(
        cost_jab=cfg.cost_jab,
        cost_hook=cfg.cost_hook,
        cost_uppercut=cfg.cost_uppercut,
    )
    got = 0
    stuck = 0
    metrics.runs += 1

    for k in range(moves):
        rem = max(1, moves_left - k)
        t_step0 = time.perf_counter()
        t_an0 = time.perf_counter()
        m = best_move(s, goal, cfg.depth, cfg.beam, moves_left=rem, weights=weights)
        t_an1 = time.perf_counter()
        metrics.analysis_time_s += (t_an1 - t_an0)
        metrics.candidates_evaluated += LAST_STATS.candidates_evaluated
        metrics.tt_hits += LAST_STATS.tt_hits

        if m is None:
            break

        exp_prog = goal_units(m.events, goal)
        stuck = stuck + 1 if goal.known() and exp_prog == 0 else 0

        # Check booster usage under legacy vs adaptive policy
        legacy_choice = _legacy_glove_choice(s, goal, avail, m, rem, stuck)
        if mode == "legacy":
            if legacy_choice is not None:
                g_kind, g_cell = legacy_choice
                avail[g_kind] = max(0, avail.get(g_kind, 0) - 1)
                metrics.boosters_by_type[g_kind] = metrics.boosters_by_type.get(g_kind, 0) + 1
                s, ev_g = apply_glove(s, g_kind, g_cell, goal=goal, refill=lambda: game.choice(cols))
                got += goal_units(ev_g, goal)
                goal = goal.after(ev_g)
                stuck = -2
                metrics.step_time_s += (time.perf_counter() - t_step0)
                if not goal.known():
                    metrics.wins += 1
                    return got, True
                continue
        else:
            in_endgame = rem <= cost_model.endgame_moves
            is_stuck = stuck >= cost_model.stuck_threshold
            if in_endgame or is_stuck:
                dec = evaluate_booster_decision(
                    s, goal, avail,
                    regular_move=m,
                    moves_left=rem,
                    timed=False,
                    stuck_count=stuck,
                    cost_model=cost_model,
                    weights=weights,
                )
                if dec.should_use and dec.glove and dec.cell:
                    g_kind, g_cell = dec.glove, dec.cell
                    avail[g_kind] = max(0, avail.get(g_kind, 0) - 1)
                    metrics.boosters_by_type[g_kind] = metrics.boosters_by_type.get(g_kind, 0) + 1
                    s, ev_g = apply_glove(s, g_kind, g_cell, goal=goal, refill=lambda: game.choice(cols))
                    got += goal_units(ev_g, goal)
                    goal = goal.after(ev_g)
                    stuck = -2
                    metrics.step_time_s += (time.perf_counter() - t_step0)
                    if not goal.known():
                        metrics.wins += 1
                        return got, True
                    continue
                elif legacy_choice is not None or dec.suppressed_unnecessary:
                    metrics.suppressed_boosters += 1

        # Regular move execution
        metrics.regular_moves += 1
        s_real, ev_real = simulate(s, m.a, m.b, goal=goal, refill=lambda: game.choice(cols))
        ok_cells, tot_cells, _ = compare_states(m.after, s_real)
        metrics.cell_matches += ok_cells
        metrics.cell_totals += tot_cells

        act_prog = goal_units(ev_real, goal)
        metrics.goal_errors.append(abs(act_prog - exp_prog))
        got += act_prog
        metrics.total_goal_units += act_prog
        goal = goal.after(ev_real)
        s = s_real
        metrics.step_time_s += (time.perf_counter() - t_step0)
        if not goal.known():
            metrics.wins += 1
            return got, True

    return got, False


def run_comparison(frames: list[str], moves: int, seeds: int, depth: int, cfg) -> dict[str, PolicyMetrics]:
    cfg.depth = depth
    store = ExperienceStore()
    learned_w = store.load_weights() if store.weights_path.exists() else STRATEGIC_WEIGHTS
    results = {
        "legacy": PolicyMetrics("legacy (базовий)"),
        "adaptive": PolicyMetrics("adaptive (оновлений)"),
    }
    for f in frames:
        img = cv2.imread(f)
        grid = detect_grid(img, cfg) if img is not None else None
        if grid is None:
            continue
        s = classify_cells(img, grid, cfg)
        goal = read_goal(img, cfg)
        if not goal.known():
            continue
        reconcile_jelly(s, goal)
        reconcile_ice(s, goal)
        left = read_counter(img, False) or 15
        counts = read_counts(img)
        if not any(counts.values()):
            counts = {"hook": 2, "jab": 2, "uppercut": 2}
        for seed in range(seeds):
            crc = zlib.crc32(f"{f}:{seed}".encode())
            GLOBAL_TT.clear()
            play_detailed(
                s.copy(), goal, "legacy", moves, left, crc, cfg, counts,
                results["legacy"], weights=DEFAULT_WEIGHTS,
            )
            play_detailed(
                s.copy(), goal, "adaptive", moves, left, crc, cfg, counts,
                results["adaptive"], weights=learned_w,
            )
    return results


def print_comparison_report(results: dict[str, PolicyMetrics]) -> None:
    print("\n=== Порівняльний звіт продуктивності та якості рішень ===")
    for key, m in results.items():
        b = m.boosters_by_type
        print(f"\nПолітика: {m.name}")
        print(f"  1. Середній час аналізу стану:        {m.avg_analysis_ms:.2f} мс")
        print(f"  2. Середній час між ходами (офлайн):  {m.avg_step_ms:.2f} мс")
        print(f"  3. Оцінено кандидатів (всього / хід): {m.candidates_evaluated} ({m.avg_candidates:.1f}/хід, TT hits: {m.tt_hits})")
        print(f"  4. Використано рукавиць за типами:    всього {m.total_boosters} (боковий/hook: {b['hook']}, прямий/jab: {b['jab']}, аперкот/uppercut: {b['uppercut']})")
        print(f"  5. Середня к-сть звичайних ходів:     {m.avg_moves_per_level:.2f}")
        print(f"  6. Частка пройдених сценаріїв:        {100.0 * m.completion_rate:.1f}% ({m.wins}/{m.runs}), зібрано цілей: {m.total_goal_units}")
        print(f"  7. Точність передбачення стану:       {100.0 * m.prediction_accuracy:.1f}% ({m.cell_matches}/{m.cell_totals})")
        print(f"  8. Середня похибка прогресу цілі:     {m.avg_goal_error:.2f} од.")
        print(f"  9. Заощаджено зайвих рукавиць:        {m.suppressed_boosters}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frames", nargs="+")
    ap.add_argument("--moves", type=int, default=6)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--budget", type=float, default=1.5)
    ap.add_argument("--only", default="", help="policies to run, comma separated (plain,adaptive,full,luck)")
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--compare", action="store_true",
                    help="детальне порівняння базової (legacy) та адаптивної (adaptive) реалізацій за 9 метриками")
    args = ap.parse_args()
    cfg = load_config()

    if args.compare:
        res = run_comparison(args.frames, args.moves, args.seeds, args.depth, cfg)
        print_comparison_report(res)
        return

    policies = {
        "plain": lambda s, g, left: best_move(s, g, args.depth, cfg.beam, moves_left=left, weights=DEFAULT_WEIGHTS),
        "adaptive": lambda s, g, left: best_move(s, g, args.depth, cfg.beam, moves_left=left, weights=STRATEGIC_WEIGHTS),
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
                row.append(f"{name} {got}{'W' if won else ''} ({time.monotonic() - t:.2f}s)")
        print(f"{f}: " + ", ".join(row), flush=True)
    print("Разом: " + ", ".join(f"{k} {total[k]} одиниць цілі, перемог {wins[k]}" for k in policies))


if __name__ == "__main__":
    sys.exit(main())
