"""Maximum-cluster boost generation, boost-to-boost combo prioritization, and context-aware execution.

Complements `bot/score.py` and `bot/search.py` by evaluating moves along three tactical axes:
  1. Max-Cluster Boost Generation: identifies moves (including gravity cascades) that merge the
     largest connected cluster of identical tiles or jelly targets to spawn high-tier specials.
  2. Boost-to-Boost Combo Priority: ranks special-special combinations (`BALL+BALL`, `BALL+BOMB`,
     `BALL+ROCKET`, `BALL+PROP`, `BOMB+BOMB`, `ROCKET+BOMB`, `PROP+BOMB`, `PROP+ROCKET`,
     `ROCKET+ROCKET`, `PROP+PROP`), create-and-activate chains, and 1-step adjacent setup moves.
  3. Context-Aware Execution Utility: rewards activating/combining boosts in high target-density
     zones or critical/congested board states, while penalizing wasteful activation on empty air
     when ample moves remain to align a stronger combo or reach objectives.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .score import BALL, BOMB, DEFAULT_WEIGHTS, STRATEGIC_WEIGHTS, WeightVector, analyze_structure

if TYPE_CHECKING:
    from .solver import Goal, Move, State

COMBO_BASE_POWER: dict[str, float] = {
    "BALL+BALL": 900.0,
    "BALL+BOMB": 820.0,
    "BALL+ROCKET": 780.0,
    "BALL+PROP": 740.0,
    "BOMB+BOMB": 620.0,
    "ROCKET+BOMB": 540.0,
    "PROP+BOMB": 500.0,
    "PROP+ROCKET": 470.0,
    "ROCKET+ROCKET": 400.0,
    "PROP+PROP": 360.0,
}

# Standalone high-tier specials whose wasteful activation carries high opportunity cost
_HIGH_TIER_SPECIALS = (BOMB, BALL)


@dataclass
class ComboAnalysis:
    """Breakdown of cluster, combo, and context-aware execution scores for a candidate move."""
    cluster_score: float = 0.0
    combo_score: float = 0.0
    context_score: float = 0.0
    setup_score: float = 0.0
    total_bonus: float = 0.0
    wasteful: bool = False


def cluster_creation_score(m: "Move", goal: "Goal", weights: WeightVector | None = None) -> float:
    """Rewards merging the largest possible cluster of same-type tiles (direct + cascade) for boost spawn."""
    w = weights or DEFAULT_WEIGHTS
    ev = m.events
    direct = ev.direct_cluster
    peak = ev.max_cluster

    score = 0.0
    if direct >= 4:
        # Super-linear scaling so 5+ clusters strictly outrank 4-clusters which outrank 3-matches
        score += w.cluster_bonus * ((direct - 3) ** 1.35)
    elif ev.created > 0:
        # Fallback if special was created via L/T shape where cluster telemetry reflects >= 4
        score += w.cluster_bonus

    # Additional credit when cascades assemble an even larger secondary cluster (5+ match down-board)
    cascade_extra = max(0, peak - max(direct, 3))
    if cascade_extra > 0:
        score += 0.7 * w.cluster_bonus * (cascade_extra ** 1.2)

    # Extra credit on jelly levels for maximizing jelly cluster spread in a single move
    if goal.jelly and ev.jelly >= 3:
        score += 0.35 * w.cluster_bonus * (ev.jelly - 2)

    return score


def evaluate_combo_move(before: "State", m: "Move", goal: "Goal",
                        moves_left: int | None = None,
                        weights: WeightVector | None = None) -> tuple[float, float]:
    """Returns `(combo_priority_bonus, setup_combo_bonus)` for `m`."""
    from .solver import is_special

    w = weights or DEFAULT_WEIGHTS
    ev = m.events
    combo_score = 0.0
    setup_score = 0.0

    # 1. Direct boost-to-boost merge (or canonical special+special pair)
    if ev.combo_kind:
        base_power = COMBO_BASE_POWER.get(ev.combo_kind, 220.0)
        # Convert base power into solver-scale priority (~100 = 1 goal unit)
        combo_score += 0.45 * base_power * w.combo_priority
    elif m.a != m.b:
        va = before.t[m.a[0]][m.a[1]]
        vb = before.t[m.b[0]][m.b[1]]
        if is_special(va) and is_special(vb):
            combo_score += 120.0 * w.combo_priority

    # 2. Simultaneous new boost creation + existing special activation chain
    if ev.created > 0 and ev.activated >= 1 and not ev.combo_kind:
        combo_score += 55.0 * w.combo_priority

    # 3. Setup move bringing two specials adjacent (ready to merge on the next move)
    if m.after is not None and (moves_left is None or moves_left >= 2) and not m.wins:
        st_b = analyze_structure(before, goal)
        st_a = analyze_structure(m.after, goal)
        new_pairs = st_a.adjacent_special_pairs - st_b.adjacent_special_pairs
        if new_pairs > 0:
            # Worth slightly less than executing an immediate winning/high-density combo,
            # but strictly encourages 1-2 move setup rather than blind firing
            setup_score += new_pairs * w.special_synergy * 1.4

    return combo_score, setup_score


def context_execution_adjustment(before: "State", m: "Move", goal: "Goal",
                                 moves_left: int | None = None,
                                 legal_moves_count: int = 8,
                                 weights: WeightVector | None = None) -> tuple[float, bool]:
    """Context-aware evaluation: amplifies dense/urgent activations and penalizes dry/wasteful ones."""
    from .solver import goal_units, is_special

    w = weights or DEFAULT_WEIGHTS
    ev = m.events
    va = before.t[m.a[0]][m.a[1]]
    vb = before.t[m.b[0]][m.b[1]]

    g_units = goal_units(ev, goal) if goal.known() else ev.ice + ev.jelly + ev.broken + ev.drop
    obstacle_hits = ev.hits + ev.cage + ev.ice + ev.jelly + ev.broken
    target_density = g_units + 0.5 * obstacle_hits

    urgent = (moves_left is not None and moves_left <= 5) or (0 < legal_moves_count <= 4) or m.wins
    is_combo = bool(ev.combo_kind) or (m.a != m.b and is_special(va) and is_special(vb))
    uses_high_special = is_combo or (va in _HIGH_TIER_SPECIALS) or (vb in _HIGH_TIER_SPECIALS)

    if is_combo:
        if target_density <= 0 and not urgent and goal.known():
            # Wasteful boost-to-boost merge with zero goal/obstacle value when ample moves remain
            return -w.waste_penalty * 0.9, True
        density_bonus = 22.0 * min(target_density, 12.0) + (85.0 if urgent else 0.0)
        return density_bonus * w.combo_priority, False

    if uses_high_special and ev.created <= 0:
        if target_density <= 0 and not urgent and goal.known():
            return -w.waste_penalty, True
        if target_density >= 3:
            return 14.0 * min(target_density, 10.0), False

    return 0.0, False


def analyze_move_combo(before: "State", m: "Move", goal: "Goal",
                       moves_left: int | None = None,
                       legal_moves_count: int = 8,
                       weights: WeightVector | None = None) -> ComboAnalysis:
    """Computes complete cluster, combo, setup, and context-aware breakdown for move `m`."""
    c_score = cluster_creation_score(m, goal, weights=weights)
    comb_score, setup_score = evaluate_combo_move(before, m, goal, moves_left=moves_left, weights=weights)
    ctx_score, wasteful = context_execution_adjustment(
        before, m, goal, moves_left=moves_left, legal_moves_count=legal_moves_count, weights=weights
    )
    # If an activation/combo was flagged as wasteful, cancel its unearned combo priority
    if wasteful and comb_score > 0:
        comb_score = 0.0
    total = c_score + comb_score + setup_score + ctx_score
    return ComboAnalysis(
        cluster_score=round(c_score, 2),
        combo_score=round(comb_score, 2),
        context_score=round(ctx_score, 2),
        setup_score=round(setup_score, 2),
        total_bonus=round(total, 2),
        wasteful=wasteful,
    )


def combo_and_cluster_bonus(before: "State", m: "Move", goal: "Goal",
                            moves_left: int | None = None,
                            legal_moves_count: int = 8,
                            weights: WeightVector | None = None) -> float:
    """Scalar tactical bonus added during strategic/adaptive beam search."""
    return analyze_move_combo(
        before, m, goal, moves_left=moves_left, legal_moves_count=legal_moves_count, weights=weights
    ).total_bonus


def select_best_cluster_or_combo(s: "State", goal: "Goal | None" = None,
                                 moves_left: int | None = None,
                                 weights: WeightVector | None = None) -> "Move | None":
    """Evaluates all legal moves on `s` using tactical cluster/combo/context heuristics and returns best."""
    from .solver import find_moves

    w = weights or STRATEGIC_WEIGHTS
    g = goal
    if g is None:
        from .solver import Goal
        g = Goal()
    moves = find_moves(s, g, final=(moves_left == 1), weights=w)
    if not moves:
        return None
    n = len(moves)
    for m in moves:
        m.score = m.value + combo_and_cluster_bonus(s, m, g, moves_left=moves_left, legal_moves_count=n, weights=w)
    return max(moves, key=lambda m: m.score)
