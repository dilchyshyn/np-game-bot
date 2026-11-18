"""Adaptive learning from actual game outcomes and prediction verification.

Responsibilities:
  1. `MoveContext`: captures complete pre-move state, selected move, coordinates, predicted score,
     expected matches/cleared tiles, and expected goal progress before a move is executed.
  2. `verify_outcome`: compares the actual post-animation board state and goal counters against the
     simulator's prediction, accounts for structural improvements (potential combinations, newly
     accessible objectives, created specials, cascade opportunities), and classifies the move as
     `successful`, `neutral`, or `unsuccessful`.
  3. `AdaptiveLearner`: updates the heuristic `WeightVector` using bounded, regularized reward
     prediction errors so the bot improves its decision strategy over time while staying stable,
     interpretable, and reproducible.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .experience import (
    EpisodeRecord,
    ExperienceStore,
    level_signature,
    state_feature_vector,
    state_situation_hash,
)
from .score import DEFAULT_WEIGHTS, WeightVector, analyze_structure

if TYPE_CHECKING:
    from .solver import Goal, Move, State


def compare_states(pred: "State", real: "State") -> tuple[int, int, list[tuple[tuple[int, int], int | None, int | None]]]:
    """Compares predicted state `pred` against observed `real` state on known non-special cells.
    Returns `(matched_cells, compared_cells, diffs)`."""
    from .solver import UNKNOWN, is_special
    if pred.R != real.R or pred.C != real.C:
        return 0, 0, []
    ok = total = 0
    diffs = []
    for r in range(pred.R):
        for c in range(pred.C):
            pv = pred.t[r][c]
            if pv is None or pv == UNKNOWN or is_special(pv):
                continue
            total += 1
            rv = real.t[r][c]
            same_piece = (pv == rv)
            same_ov = (pred.ov[r][c] == real.ov[r][c])
            same_jelly = (pred.jelly[r][c] == real.jelly[r][c])
            if same_piece and same_ov and same_jelly:
                ok += 1
            else:
                diffs.append(((r, c), pv, rv))
    return ok, total, diffs


@dataclass
class MoveContext:
    """Saved pre-move state and prediction before executing a move."""
    state_before: "State"
    goal_before: "Goal"
    move: "Move"
    coords_px: tuple[tuple[int, int], tuple[int, int]] | None
    moves_left_before: int | None
    predicted_goal_units: int
    timestamp: float
    used_booster: str | None = None
    level_sig: tuple | str = ()


def capture_move_context(state_before: "State", goal_before: "Goal", move: "Move",
                         coords_px: tuple[tuple[int, int], tuple[int, int]] | None = None,
                         moves_left: int | None = None,
                         used_booster: str | None = None,
                         grid=None,
                         level_sig: tuple | str = ()) -> MoveContext:
    from .solver import goal_units
    if coords_px is None and grid is not None:
        coords_px = (grid.center(*move.a), grid.center(*move.b))
    return MoveContext(
        state_before=state_before.copy(),
        goal_before=goal_before,
        move=move,
        coords_px=coords_px,
        moves_left_before=moves_left,
        predicted_goal_units=goal_units(move.events, goal_before),
        timestamp=time.time(),
        used_booster=used_booster,
        level_sig=level_sig,
    )


def verify_outcome(ctx: MoveContext, state_after: "State", goal_after: "Goal",
                   moves_left_after: int | None = None) -> EpisodeRecord:
    """Compares actual outcome after animation against `ctx` prediction and classifies the result.

    Important rule: A move is NOT classified as `unsuccessful` simply because it produced zero
    immediate goal progress if it improved board structure (created specials, unlocked blockers
    or cages, increased accessible targets, or increased available combinations).
    """
    from .solver import find_moves

    pred_after = ctx.move.after or ctx.state_before
    ok, total, diffs = compare_states(pred_after, state_after)
    match_rate = (ok / total) if total > 0 else 1.0

    # Actual goal progress from badge counters (when available) or board delta
    actual_goal_units = 0
    if ctx.goal_before.left and goal_after.left is not None:
        for name in ctx.goal_before.names():
            before_n = ctx.goal_before.left.get(name)
            if before_n is None:
                continue
            if name in goal_after.done:
                after_n = 0
            else:
                after_n = goal_after.left.get(name, before_n)
            actual_goal_units += max(0, before_n - after_n)
    else:
        actual_goal_units = ctx.predicted_goal_units

    st_before = analyze_structure(ctx.state_before, ctx.goal_before)
    st_after = analyze_structure(state_after, goal_after)

    moves_before_cnt = len(find_moves(ctx.state_before, ctx.goal_before))
    moves_after_cnt = len(find_moves(state_after, goal_after))

    delta_access = st_after.accessible_targets - st_before.accessible_targets
    delta_specials = st_after.special_count - st_before.special_count
    delta_mobility = moves_after_cnt - moves_before_cnt
    delta_blockers_cleared = (st_before.blocker_count - st_after.blocker_count) + (
        st_before.cage_count - st_after.cage_count
    )

    notes: list[str] = []
    if actual_goal_units > ctx.predicted_goal_units:
        notes.append(f"cascade_bonus:+{actual_goal_units - ctx.predicted_goal_units}_goal")
    elif actual_goal_units < ctx.predicted_goal_units:
        notes.append(f"goal_shortfall:{actual_goal_units}_vs_{ctx.predicted_goal_units}")
    if match_rate < 0.85 and total >= 10:
        notes.append(f"board_divergence:{match_rate:.2f}")
    if delta_specials > 0:
        notes.append(f"specials_gained:+{delta_specials}")
    if delta_blockers_cleared > 0:
        notes.append(f"obstacles_opened:+{delta_blockers_cleared}")
    if delta_access > 0:
        notes.append(f"access_improved:+{delta_access}")

    # Multi-criteria outcome classification (considers both immediate goal progress and structural setup)
    structural_gain = (
        delta_specials > 0
        or (ctx.move.events.created > 0 and match_rate >= 0.7)
        or delta_blockers_cleared > 0
        or delta_access >= 2
        or delta_mobility >= 3
    )

    if actual_goal_units > 0 and actual_goal_units >= ctx.predicted_goal_units:
        verdict = "successful"
    elif actual_goal_units > 0 and structural_gain:
        verdict = "successful"
    elif actual_goal_units == 0 and structural_gain and ctx.predicted_goal_units == 0:
        # Setup move that built specials, opened blockers, or improved board structure as planned
        verdict = "successful" if (delta_specials > 0 or delta_blockers_cleared >= 2) else "neutral"
    elif actual_goal_units < ctx.predicted_goal_units and actual_goal_units == 0 and not structural_gain:
        verdict = "unsuccessful"
    elif actual_goal_units == 0 and not structural_gain and delta_mobility <= -2:
        verdict = "unsuccessful"
    else:
        verdict = "neutral"

    # Compute bounded reward / surprise signal in [-1.0, +1.0] for weight updates
    goal_diff = actual_goal_units - ctx.predicted_goal_units
    # Consuming specials in a successful combo/activation is intentional, not structural loss
    eff_delta_specials = max(0, delta_specials) if verdict == "successful" else delta_specials
    eff_delta_mobility = max(0, delta_mobility) if (verdict == "successful" and not goal_after.known()) else delta_mobility
    struct_score = (
        0.35 * eff_delta_specials
        + 0.20 * delta_blockers_cleared
        + 0.10 * max(-3, min(3, delta_access))
        + 0.05 * max(-4, min(4, eff_delta_mobility))
    )
    raw_signal = 0.25 * goal_diff + struct_score + (0.2 if verdict == "successful" else -0.3 if verdict == "unsuccessful" else 0.0)
    if verdict == "successful" and actual_goal_units > 0:
        raw_signal = max(raw_signal, 0.15)
    reward_signal = max(-1.0, min(1.0, round(raw_signal, 4)))

    return EpisodeRecord(
        timestamp=ctx.timestamp,
        level_sig=level_signature(ctx.state_before, ctx.goal_before),
        situation_hash=state_situation_hash(ctx.state_before, ctx.goal_before, ctx.moves_left_before),
        features=state_feature_vector(ctx.state_before, ctx.goal_before, ctx.moves_left_before),
        move_a=ctx.move.a,
        move_b=ctx.move.b,
        moves_left=ctx.moves_left_before,
        goal_names=ctx.goal_before.names(),
        goal_left_before=dict(ctx.goal_before.left),
        goal_left_after=dict(goal_after.left),
        predicted_score=round(ctx.move.score, 2),
        predicted_goal_units=ctx.predicted_goal_units,
        predicted_cleared=ctx.move.events.cleared,
        predicted_ice=ctx.move.events.ice,
        predicted_jelly=ctx.move.events.jelly,
        predicted_hits=ctx.move.events.hits,
        predicted_created=ctx.move.events.created,
        actual_goal_units=actual_goal_units,
        actual_cell_match_rate=round(match_rate, 4),
        structural_delta_access=delta_access,
        structural_delta_specials=delta_specials,
        structural_delta_mobility=delta_mobility,
        verdict=verdict,
        reward_signal=reward_signal,
        discrepancy_notes=notes,
        used_booster=ctx.used_booster,
        predicted_max_cluster=ctx.move.events.max_cluster,
        combo_kind=ctx.move.events.combo_kind,
    )


class AdaptiveLearner:
    """Lightweight, interpretable, and reproducible adaptive weight learner.

    Adjusts heuristic weights based on verified `EpisodeRecord` outcomes using bounded TD-like
    updates with L2 shrinkage toward proven baseline priors. Never modifies simulator rules.
    """

    def __init__(self, store: ExperienceStore | None = None, lr: float = 0.03, reg: float = 0.02,
                 learning_rate: float | None = None, enabled: bool = True):
        self.store = store or ExperienceStore()
        self.lr = learning_rate if learning_rate is not None else lr
        self.reg = reg
        self.enabled = enabled

    @property
    def weights(self) -> WeightVector:
        return self.store.weights

    def active_weights(self, enable_structural: bool = True) -> WeightVector:
        w = self.store.weights.copy()
        if enable_structural and w.structural_scale <= 0.0:
            w.structural_scale = 1.0
        return w

    def update_from_episode(self, ep: EpisodeRecord, persist: bool = True) -> WeightVector:
        """Updates weights according to the active features of the move and its verified outcome."""
        if not self.enabled:
            self.store.record_episode(ep, persist=persist)
            return self.store.weights
        w = self.store.weights.copy()
        base = DEFAULT_WEIGHTS
        sig = ep.reward_signal
        lr = self.lr

        def step(curr: float, prior: float, grad_dir: float) -> float:
            updated = curr + lr * prior * sig * grad_dir - self.reg * (curr - prior)
            return round(updated, 4)

        # Credit assignment to features involved in the move
        if ep.predicted_ice > 0 or "ice" in ep.goal_names:
            if "ice" in ep.goal_names:
                w.goal_ice = step(w.goal_ice, base.goal_ice, 1.0 if ep.predicted_ice > 0 else -0.3)
            else:
                w.non_goal_ice = step(w.non_goal_ice, base.non_goal_ice, 0.5)

        if ep.predicted_jelly > 0 or "jelly" in ep.goal_names:
            w.goal_jelly = step(w.goal_jelly, base.goal_jelly, 1.0 if ep.predicted_jelly > 0 else -0.3)

        if "blocks" in ep.goal_names and ep.predicted_hits > 0:
            w.goal_blocks = step(w.goal_blocks, base.goal_blocks, 1.0)
        elif ep.predicted_hits > 0:
            if "ice" in ep.goal_names:
                w.ice_blocker_hit = step(w.ice_blocker_hit, base.ice_blocker_hit, 0.8)
            else:
                w.plain_blocker_hit = step(w.plain_blocker_hit, base.plain_blocker_hit, 0.8)

        if ep.predicted_created > 0:
            w.create_scale = step(w.create_scale, base.create_scale, 1.0)

        if ep.structural_delta_access != 0:
            w.objective_access = step(
                w.objective_access, base.objective_access,
                1.0 if ep.structural_delta_access > 0 else -0.5
            )

        if ep.structural_delta_mobility != 0:
            w.mobility = step(
                w.mobility, base.mobility,
                1.0 if ep.structural_delta_mobility > 0 else -0.5
            )

        if ep.structural_delta_specials > 0:
            w.special_synergy = step(w.special_synergy, base.special_synergy, 0.8)

        # If actual outcome exceeded prediction via cascades, slightly boost cascade_depth and future_discount
        if ep.actual_goal_units > ep.predicted_goal_units:
            w.cascade_depth = step(w.cascade_depth, base.cascade_depth, 1.0)
            w.future_discount = step(w.future_discount, base.future_discount, 0.5)

        if ep.predicted_max_cluster >= 4:
            w.cluster_bonus = step(w.cluster_bonus, base.cluster_bonus, 1.0)

        if ep.combo_kind:
            w.combo_priority = step(w.combo_priority, base.combo_priority, 1.0)
            if ep.verdict == "unsuccessful":
                w.waste_penalty = step(w.waste_penalty, base.waste_penalty, -1.0)

        if "jelly" in ep.goal_names and ep.predicted_created > 0:
            w.jelly_potential_scale = step(w.jelly_potential_scale, base.jelly_potential_scale, 0.6)

        w.clamp()
        self.store.record_episode(ep, persist=persist)
        if persist:
            self.store.save_weights(w, note=f"ep:{ep.verdict}:{ep.level_sig}")
        else:
            self.store.weights = w
        return w

    def adjust_moves_with_experience(self, s: "State", goal: "Goal", moves: list["Move"],
                                     moves_left: int | None = None,
                                     level_sig: tuple | str = ()) -> list["Move"]:
        """Uses historical experience from similar board situations to refine candidate move scores."""
        from dataclasses import replace
        if not moves or not self.store.episodes:
            return moves
        similar = self.store.query_similar(s, goal, moves_left, top_k=8)
        if not similar:
            return moves

        # Compute empirical success of special creation, direct hits, combos, and large clusters
        create_rewards = [e.reward_signal for e in similar if e.predicted_created > 0]
        hit_rewards = [e.reward_signal for e in similar if e.predicted_hits > 0]
        combo_rewards = [e.reward_signal for e in similar if e.combo_kind]
        cluster_rewards = [e.reward_signal for e in similar if e.predicted_max_cluster >= 4]
        create_bias = (sum(create_rewards) / len(create_rewards)) if create_rewards else 0.0
        hit_bias = (sum(hit_rewards) / len(hit_rewards)) if hit_rewards else 0.0
        combo_bias = (sum(combo_rewards) / len(combo_rewards)) if combo_rewards else 0.0
        cluster_bias = (sum(cluster_rewards) / len(cluster_rewards)) if cluster_rewards else 0.0

        out = []
        for m in moves:
            adj = 0.0
            if m.events.created > 0 and abs(create_bias) > 0.05:
                adj += 15.0 * create_bias
            if m.events.hits > 0 and abs(hit_bias) > 0.05:
                adj += 10.0 * hit_bias * min(m.events.hits, 4)
            if m.events.combo_kind and abs(combo_bias) > 0.05:
                adj += 25.0 * combo_bias
            if m.events.max_cluster >= 4 and abs(cluster_bias) > 0.05:
                adj += 12.0 * cluster_bias
            for ep in similar:
                if {m.a, m.b} == {ep.move_a, ep.move_b}:
                    adj += 20.0 * ep.reward_signal
            out.append(replace(m, score=m.score + adj) if adj != 0.0 else m)
        out.sort(key=lambda m: m.score, reverse=True)
        return out
