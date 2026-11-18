"""Move search, beam search planning, transposition caching, and speculative precomputation.

Provides:
  - `TranspositionTable`: bounded cache of evaluated `(state_key, goal_key, depth, moves_left)`
    nodes and `find_moves` expansions so overlapping beam search branches and speculative checks
    never re-simulate identical states.
  - `adaptive_depth`: dynamically adjusts search depth based on board branching factor, remaining
    goal units, and time/move constraints.
  - `search_ranked_moves` / `search_best_move`: multi-step beam search supporting both baseline
    evaluation and adaptive `WeightVector` + structural evaluation, plus optional parallel
    evaluation of top beam candidates.
"""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .score import WeightVector, structural_bonus

if TYPE_CHECKING:
    from .solver import Cell, Goal, Move, State


@dataclass
class SearchStats:
    """Telemetry collected during a move search for benchmarking and diagnostics."""
    elapsed_ms: float = 0.0
    candidates_generated: int = 0
    simulations_run: int = 0
    tt_hits: int = 0
    tt_misses: int = 0
    depth_used: int = 0
    beam_used: int = 0

    @property
    def candidates_evaluated(self) -> int:
        return self.candidates_generated


class TranspositionTable:
    """Thread-safe bounded LRU transposition table for state evaluations and legal moves."""

    def __init__(self, max_size: int = 4096):
        self.max_size = max_size
        self._best: OrderedDict[tuple, tuple[float, tuple[int, int], tuple[int, int]]] = OrderedDict()
        self._moves: OrderedDict[tuple, list] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def clear(self) -> None:
        with self._lock:
            self._best.clear()
            self._moves.clear()
            self.hits = 0
            self.misses = 0

    def get_best(self, key: tuple) -> tuple[float, tuple[int, int], tuple[int, int]] | None:
        with self._lock:
            val = self._best.get(key)
            if val is not None:
                self._best.move_to_end(key)
                self.hits += 1
                return val
            self.misses += 1
            return None

    def put_best(self, key: tuple, score: float, a: tuple[int, int], b: tuple[int, int]) -> None:
        with self._lock:
            self._best[key] = (score, a, b)
            self._best.move_to_end(key)
            if len(self._best) > self.max_size:
                self._best.popitem(last=False)

    def get_moves(self, key: tuple) -> list | None:
        with self._lock:
            val = self._moves.get(key)
            if val is not None:
                self._moves.move_to_end(key)
                self.hits += 1
                return val
            self.misses += 1
            return None

    def put_moves(self, key: tuple, moves: list) -> None:
        with self._lock:
            self._moves[key] = moves
            self._moves.move_to_end(key)
            if len(self._moves) > self.max_size:
                self._moves.popitem(last=False)


GLOBAL_TT = TranspositionTable(max_size=4096)
LAST_STATS = SearchStats()


def adaptive_depth(s: "State", goal: "Goal", base_depth: int, moves_left: int | None = None,
                   timed: bool = False, candidate_count: int | None = None) -> int:
    """Computes effective search depth based on board complexity, goal remaining, and moves left."""
    d = base_depth
    if moves_left is not None:
        d = max(1, min(d, moves_left))
    if timed:
        return min(d, 2)
    # Near completion with plenty of moves left: depth 2 is sufficient and much faster
    if moves_left is not None and moves_left >= 6 and goal.counted() and 0 < sum(goal.left.values()) <= 3:
        d = min(d, 2)
    # If branching factor is very small (<= 4 legal moves), we can afford +1 depth safely
    if candidate_count is not None and 0 < candidate_count <= 4 and d == base_depth and (
        moves_left is None or moves_left > d
    ):
        d = min(base_depth + 1, 4)
    return d


def _clone_moves(template_moves: list["Move"], goal: "Goal", final: bool,
                 weights: WeightVector | None) -> list["Move"]:
    from .solver import Move
    out = []
    for tm in template_moves:
        m = Move(tm.a, tm.b, tm.events, after=tm.after)
        m.value = m.score = tm.events.value(goal, final, weights=weights)
        out.append(m)
    return out


def cached_find_moves(s: "State", goal: "Goal", final: bool = False,
                      weights: WeightVector | None = None,
                      tt: TranspositionTable | None = None) -> list["Move"]:
    """Finds all legal moves from state `s`, reusing cached simulations when possible."""
    from .solver import find_moves, _REFILL
    if tt is None or _REFILL is not None:
        return find_moves(s, goal, final=final, weights=weights)
    # Propeller target choice depends on active goal flags (colors, ice, jelly, blocks), not badge numbers
    prop_goal_sig = (tuple(sorted(goal.colors)), goal.ice, goal.jelly, goal.blocks, goal.drop)
    mkey = (s.key(), id(s.flow), prop_goal_sig)
    cached = tt.get_moves(mkey)
    if cached is not None:
        return _clone_moves(cached, goal, final, weights)
    moves = find_moves(s, goal, final=final, weights=weights)
    tt.put_moves(mkey, moves)
    return _clone_moves(moves, goal, final, weights)


def search_ranked_moves(s: "State", goal: "Goal | None" = None, depth: int = 2, beam: int = 8,
                        exclude: set[tuple["Cell", "Cell"]] = frozenset(),
                        moves_left: int | None = None,
                        weights: WeightVector | None = None,
                        tt: TranspositionTable | None = None,
                        parallel_workers: int = 1) -> list["Move"]:
    """Beam search of depth `depth` and width `beam` with transposition caching and structural scoring."""
    from .combos import combo_and_cluster_bonus
    from .solver import FUTURE, V_WIN, Goal, _REFILL, _wins_whatever_targets, jelly_potential, potential_weight

    t0 = time.perf_counter()
    goal = goal or Goal()
    if moves_left is not None:
        depth = max(1, min(depth, moves_left))

    use_tt = tt if (tt is not None and _REFILL is None) else None
    final = moves_left == 1
    raw_moves = cached_find_moves(s, goal, final=final, weights=weights, tt=use_tt)
    moves = [m for m in raw_moves if (m.a, m.b) not in exclude]
    if not moves:
        LAST_STATS.elapsed_ms = (time.perf_counter() - t0) * 1000.0
        LAST_STATS.candidates_generated = 0
        LAST_STATS.depth_used = depth
        LAST_STATS.beam_used = beam
        return []

    counted = goal.counted()
    discount = weights.future_discount if weights is not None else FUTURE
    has_struct = weights is not None and weights.structural_scale > 0.0
    n_legal = len(moves)

    base_jelly = jelly_potential(s, goal) if goal.jelly else 0.0
    j_scale = potential_weight(s) * (weights.jelly_potential_scale if weights is not None else 1.0) if goal.jelly else 0.0

    for m in moves:
        m.wins = counted and not goal.after(m.events).known() and _wins_whatever_targets(s, m, goal)
        if m.wins:
            m.value = m.score = m.value + V_WIN
            continue
        if goal.jelly and moves_left != 1 and m.after is not None:
            m.value += j_scale * (jelly_potential(m.after, goal.after(m.events)) - base_jelly)
        if has_struct and m.after is not None:
            b_val = structural_bonus(s, m.after, m.a, m.b, goal, weights)
            c_val = combo_and_cluster_bonus(s, m, goal, moves_left=moves_left,
                                            legal_moves_count=n_legal, weights=weights)
            m.value += b_val + c_val
        m.score = m.value

    moves.sort(key=lambda m: m.value, reverse=True)

    if depth > 1 and not moves[0].wins:
        candidates = [m for m in moves[:beam] if not m.wins]
        next_left = None if moves_left is None else moves_left - 1

        def eval_candidate(m: "Move") -> float:
            g_after = goal.after(m.events)
            w_sig = None if weights is None else tuple(weights.to_dict().values())
            bkey = (m.after.key(), id(m.after.flow), g_after.key(), depth - 1, beam, next_left, w_sig) if use_tt else None
            if bkey is not None:
                hit = use_tt.get_best(bkey)
                if hit is not None:
                    return m.value + discount * hit[0]
            sub_moves = search_ranked_moves(
                m.after, g_after, depth - 1, beam,
                moves_left=next_left, weights=weights, tt=use_tt, parallel_workers=1
            )
            if not sub_moves:
                return m.value
            nxt = max(sub_moves, key=lambda x: x.score)
            if bkey is not None:
                use_tt.put_best(bkey, nxt.score, nxt.a, nxt.b)
            extra = 0.0
            if has_struct:
                extra = weights.structural_scale * weights.mobility * min(len(sub_moves), 12)
            return m.value + extra + discount * nxt.score

        if parallel_workers > 1 and len(candidates) > 2:
            with ThreadPoolExecutor(max_workers=parallel_workers) as pool:
                scores = list(pool.map(eval_candidate, candidates))
            for m, sc in zip(candidates, scores):
                m.score = sc
        else:
            for m in candidates:
                m.score = eval_candidate(m)
        moves.sort(key=lambda m: m.score, reverse=True)

    LAST_STATS.elapsed_ms = (time.perf_counter() - t0) * 1000.0
    LAST_STATS.candidates_generated = len(moves)
    LAST_STATS.depth_used = depth
    LAST_STATS.beam_used = beam
    if use_tt is not None:
        LAST_STATS.tt_hits = use_tt.hits
        LAST_STATS.tt_misses = use_tt.misses
    return moves
