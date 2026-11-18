"""Booster conservation and long-term strategic planning for glove boosters.

The game provides three scarce account-wide glove boosters:
  - `hook`: sideways glove (clears a row)
  - `jab`: object-targeting glove (clears one chosen cell)
  - `uppercut`: upward glove (clears a column)

Before recommending any booster, `evaluate_booster_decision` executes a strict 6-step gate:
  1. Generate all valid regular moves.
  2. Evaluate their immediate effectiveness.
  3. Estimate their multi-step consequences (`ranked_moves`).
  4. Determine whether a realistic path to completing the objectives exists without a booster.
  5. Estimate how many moves the booster saves (`moves_saved`).
  6. Compare utility using the cost model:
       `utility = expected_progress - move_cost - booster_cost(glove_type, remaining_inventory)`
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .solver import Goal, Move, State


@dataclass
class BoosterCostModel:
    """Independently configurable usage costs and conservation parameters per glove type.
    Units are on the same scale as solver move evaluation (`100.0 = 1 goal unit`).
    """
    cost_jab: float = 320.0          # single-cell targeting glove (cheapest, surgical)
    cost_hook: float = 480.0         # horizontal row-clearing glove
    cost_uppercut: float = 520.0     # vertical column-clearing glove (highest value on drop/columns)
    move_cost: float = 80.0          # implicit cost of spending one regular move
    scarcity_penalty: float = 180.0  # extra penalty scaled by 1 / remaining_count
    min_utility_margin: float = 120.0  # how much booster utility must beat the best regular move
    max_boosters_per_level: int = 0
    endgame_moves: int = 3
    endgame_seconds: int = 10
    stuck_threshold: int = 3
    min_stuck_progress: int = 4

    def base_cost(self, glove: str) -> float:
        return {
            "jab": self.cost_jab,
            "hook": self.cost_hook,
            "uppercut": self.cost_uppercut,
        }.get(glove, 500.0)

    def effective_cost(self, glove: str, count_left: int) -> float:
        if count_left <= 0:
            return float("inf")
        # Preserve the last remaining glove of any type much more aggressively
        scarcity = self.scarcity_penalty / max(count_left, 1)
        if count_left == 1:
            scarcity += 150.0
        return self.base_cost(glove) + scarcity


@dataclass
class BoosterDecision:
    """Result of the 6-step booster evaluation gate."""
    should_use: bool
    glove: str | None = None
    cell: tuple[int, int] | None = None
    reason: str = ""
    booster_utility: float = 0.0
    regular_utility: float = 0.0
    moves_saved: float = 0.0
    realistic_regular_path: bool = True
    plan_length: int = 0
    unnecessary_suppressed: bool = False  # True if an older naive rule would have used a glove but conservation blocked it
    candidates_evaluated: list[dict] = field(default_factory=list)

    @property
    def suppressed_unnecessary(self) -> bool:
        return self.unnecessary_suppressed

    @property
    def net_utility(self) -> float:
        return self.booster_utility - max(self.regular_utility, 0.0)


def estimate_regular_trajectory(s: "State", goal: "Goal", regular_moves: list["Move"],
                                best_move: "Move | None", moves_left: int | None,
                                beam: int = 6) -> tuple[bool, float, float]:
    """Determines whether regular moves have a realistic trajectory to complete the level.
    Returns `(has_realistic_path, expected_regular_progress, best_multi_step_units)`."""
    from .solver import goal_units, win_line

    if not goal.known():
        return True, 0.0, 0.0
    if best_move is not None and best_move.wins:
        return True, float(sum(goal.left.values()) or 1), float(sum(goal.left.values()) or 1)

    total_needed = sum(goal.left.values()) if goal.counted() else 10
    imm_units = goal_units(best_move.events, goal) if best_move else 0

    # Estimate multi-step progress from the best move's look-ahead score
    # (score = value + FUTURE * next_score; 100 pts ≈ 1 goal unit)
    lookahead_score = best_move.score if best_move else 0.0
    est_multi_units = max(float(imm_units), lookahead_score / 115.0)

    if moves_left is not None and moves_left <= 4 and goal.counted():
        if win_line(s, goal, moves_left, beam=beam):
            return True, lookahead_score, float(total_needed)

    if moves_left is None:
        return (imm_units > 0 or lookahead_score >= 120.0), lookahead_score, est_multi_units

    # Rate required per move vs estimated rate from regular play
    req_rate = total_needed / max(moves_left, 1)
    achievable_rate = max(est_multi_units / min(max(moves_left, 1), 2.0), 0.8 if imm_units > 0 else 0.0)

    if moves_left <= 3 and goal.counted():
        # In the last 3 moves, we need an explicit win line or enough multi-step units
        realistic = est_multi_units >= total_needed * 0.9
    else:
        realistic = achievable_rate >= req_rate * 0.55 or imm_units >= 2 or lookahead_score >= 300.0

    return realistic, lookahead_score, est_multi_units


def evaluate_booster_decision(
    s: "State",
    goal: "Goal",
    counts: dict[str, int | None],
    moves_left: int | None = None,
    timed: bool = False,
    stuck_steps: int = 0,
    boost_moves: int | None = None,
    boost_seconds: int | None = None,
    boost_stuck: int | None = None,
    boost_stuck_min: int | None = None,
    boost_max: int | None = None,
    cost_model: BoosterCostModel | None = None,
    regular_moves: list["Move"] | None = None,
    best_regular: "Move | None" = None,
    regular_move: "Move | None" = None,
    stuck_count: int | None = None,
    weights=None,
) -> BoosterDecision:
    """Executes the 6-step booster policy and cost-utility comparison."""
    from .solver import find_moves, glove_options, glove_plan, goal_units

    cm = cost_model or BoosterCostModel()
    if best_regular is None and regular_move is not None:
        best_regular = regular_move
    if stuck_count is not None:
        stuck_steps = stuck_count
    if boost_moves is None:
        boost_moves = cm.endgame_moves
    if boost_seconds is None:
        boost_seconds = cm.endgame_seconds
    if boost_stuck is None:
        boost_stuck = cm.stuck_threshold
    if boost_stuck_min is None:
        boost_stuck_min = cm.min_stuck_progress
    if boost_max is None:
        boost_max = cm.max_boosters_per_level

    clean_counts = {k: (v or 0) for k, v in counts.items()}
    if sum(clean_counts.values()) <= 0 or moves_left is None or moves_left < 1:
        return BoosterDecision(should_use=False, reason="no_gloves_or_moves")

    # Step 1 & 2: Generate all valid regular moves and evaluate immediate effectiveness
    if regular_moves is None:
        regular_moves = find_moves(s, goal, final=(not timed and moves_left == 1), weights=weights)
    if best_regular is None and regular_moves:
        best_regular = max(regular_moves, key=lambda m: m.score)

    if best_regular is not None and best_regular.wins:
        return BoosterDecision(
            should_use=False,
            reason="regular_move_wins",
            regular_utility=best_regular.score - cm.move_cost,
            realistic_regular_path=True,
            unnecessary_suppressed=True,
        )

    # Step 3 & 4: Estimate multi-step consequences and whether a realistic regular path exists
    realistic_path, reg_progress, est_multi_units = estimate_regular_trajectory(
        s, goal, regular_moves, best_regular, None if timed else moves_left
    )
    reg_imm_units = goal_units(best_regular.events, goal) if best_regular else 0
    reg_utility = reg_progress - cm.move_cost

    # Check if we are even in a window where boosters may be considered
    in_endgame = moves_left <= (boost_seconds if timed else boost_moves)
    in_stuck = (not timed) and boost_stuck > 0 and stuck_steps >= boost_stuck

    if not in_endgame and not in_stuck:
        return BoosterDecision(
            should_use=False,
            reason="outside_booster_window",
            regular_utility=reg_utility,
            realistic_regular_path=realistic_path,
        )

    # Do NOT use a booster when the current regular move already makes meaningful progress
    # (including hitting blockers/cages, sinking drop items, creating/activating specials, or strong look-ahead)
    if in_stuck and not in_endgame:
        ev_reg = best_regular.events if best_regular else None
        making_subgoal_progress = bool(
            ev_reg and (
                reg_imm_units > 0
                or ev_reg.hits > 0
                or ev_reg.cage > 0
                or (goal.drop and ev_reg.sink > 0)
                or ev_reg.created > 0
                or ev_reg.activated > 0
            )
        )
        if making_subgoal_progress or (best_regular and best_regular.score >= 180.0):
            return BoosterDecision(
                should_use=False,
                reason="regular_move_has_subgoal_or_followup_progress",
                regular_utility=reg_utility,
                realistic_regular_path=True,
                unnecessary_suppressed=True,
            )

    # Step 5 & 6: Evaluate all available glove options under the cost model
    opts = glove_options(s, goal, clean_counts)
    if not opts:
        return BoosterDecision(
            should_use=False,
            reason="no_glove_options",
            regular_utility=reg_utility,
            realistic_regular_path=realistic_path,
        )

    avg_reg_rate = max(reg_imm_units, 1.0)
    base_best_goal = max((goal_units(m.events, goal) for m in regular_moves), default=0)
    evaluated = []
    best_opt = None
    best_b_util = float("-inf")
    best_saved = 0.0

    for glove, cell, after, ev in opts:
        g_units = goal_units(ev, goal)
        g_after = goal.after(ev)
        completes_all = goal.counted() and not g_after.known()
        # Next best move on the board after the glove (since a glove does not spend a move!)
        follow_moves = find_moves(after, g_after, final=(not timed and moves_left == 1))
        follow_best_goal = max((goal_units(m.events, g_after) for m in follow_moves), default=0)
        follow_goal_delta = max(0, follow_best_goal - base_best_goal)
        follow_wins = goal.counted() and any(not g_after.after(m.events).known() for m in follow_moves)

        win_bonus = 1500.0 if completes_all else (1000.0 if follow_wins else 0.0)
        # Value strictly by goal progress + unlocked follow-up goal units + win completion
        expected_progress = 100.0 * g_units + (0.0 if completes_all else 65.0 * follow_goal_delta) + win_bonus
        b_cost = cm.effective_cost(glove, clean_counts.get(glove, 0))
        # A glove does not spend a move, so move_cost = 0 for the glove action itself
        b_utility = expected_progress - b_cost
        moves_saved = g_units / avg_reg_rate

        cand_info = {
            "glove": glove,
            "cell": cell,
            "goal_units": g_units,
            "expected_progress": round(expected_progress, 1),
            "booster_cost": round(b_cost, 1),
            "utility": round(b_utility, 1),
            "moves_saved": round(moves_saved, 2),
            "wins_immediately_or_next": completes_all or follow_wins,
        }
        evaluated.append(cand_info)
        if b_utility > best_b_util or (b_utility == best_b_util and g_units > (best_opt[4] if best_opt else -1)):
            best_b_util = b_utility
            best_saved = moves_saved
            best_opt = (glove, cell, after, ev, g_units, b_cost, completes_all or follow_wins)

    # Case A: Stuck mid-level (3+ hints with 0 immediate & low future progress)
    if in_stuck and not in_endgame and best_opt is not None:
        glove, cell, _, ev, g_units, b_cost, wins_soon = best_opt
        total_needed = sum(goal.left.values()) if goal.counted() else 10
        approaching_end = (total_needed <= 12) or (moves_left is not None and moves_left <= 8) or goal.jelly
        if (
            approaching_end
            and g_units >= boost_stuck_min
            and (wins_soon or best_b_util >= max(reg_utility, 0.0) + cm.min_utility_margin)
        ):
            return BoosterDecision(
                should_use=True,
                glove=glove,
                cell=cell,
                reason=f"stuck_{stuck_steps}_moves_glove_gives_{g_units}",
                booster_utility=best_b_util,
                regular_utility=reg_utility,
                moves_saved=best_saved,
                realistic_regular_path=False,
                plan_length=1,
                candidates_evaluated=evaluated,
            )
        return BoosterDecision(
            should_use=False,
            reason="stuck_booster_below_cost_threshold",
            booster_utility=best_b_util,
            regular_utility=reg_utility,
            moves_saved=best_saved,
            realistic_regular_path=realistic_path,
            unnecessary_suppressed=(g_units >= boost_stuck_min),
            candidates_evaluated=evaluated,
        )

    # Case B: Endgame rescue — check `glove_plan` (only when regular moves cannot win via `win_line`)
    plan = glove_plan(
        s, goal, clean_counts,
        moves_left=1 if timed else moves_left,
        width=3 if timed else 6,
    )
    if plan == []:
        # Regular moves win on their own!
        return BoosterDecision(
            should_use=False,
            reason="win_line_exists_without_gloves",
            booster_utility=best_b_util,
            regular_utility=reg_utility,
            realistic_regular_path=True,
            unnecessary_suppressed=True,
            candidates_evaluated=evaluated,
        )
    if plan is None:
        # Even gloves cannot save the level right now: conserve account-wide gloves!
        return BoosterDecision(
            should_use=False,
            reason="no_winning_glove_plan_conserve",
            booster_utility=best_b_util,
            regular_utility=reg_utility,
            realistic_regular_path=False,
            candidates_evaluated=evaluated,
        )
    if boost_max and len(plan) > boost_max:
        return BoosterDecision(
            should_use=False,
            reason=f"plan_needs_{len(plan)}_exceeds_max_{boost_max}",
            booster_utility=best_b_util,
            regular_utility=reg_utility,
            realistic_regular_path=False,
            plan_length=len(plan),
            candidates_evaluated=evaluated,
        )

    # If more than 1 move is left and a regular move makes progress toward the goal (and it's not
    # a jelly-spreading setup that needs multiple moves to propagate), defer spending the glove
    # so the regular move + refill has a chance to finish the level with 0 boosters.
    if not timed and moves_left >= 2 and reg_imm_units > 0 and goal.counted() and not goal.jelly:
        rem_after_reg = sum(goal.after(best_regular.events).left.values())
        if len(plan) == 1 or rem_after_reg <= (moves_left - 1) * max(reg_imm_units, 2):
            return BoosterDecision(
                should_use=False,
                reason="regular_move_reduces_goal_defer_glove",
                booster_utility=best_b_util,
                regular_utility=reg_utility,
                moves_saved=best_saved,
                realistic_regular_path=True,
                plan_length=len(plan),
                unnecessary_suppressed=True,
                candidates_evaluated=evaluated,
            )

    # Among winning 1-glove plans, prefer the lowest-cost glove (`jab` < `hook` < `uppercut`)
    glove, cell = plan[0]
    if len(plan) == 1:
        from .solver import win_line
        winning_cands = [c for c in evaluated if c["wins_immediately_or_next"]]
        if not winning_cands and not timed and moves_left > 1:
            for c_info, (_, _, after_g, ev_g) in zip(evaluated, opts):
                if win_line(after_g, goal.after(ev_g), moves_left, beam=6):
                    winning_cands.append(c_info)
        if winning_cands:
            best_win_cand = max(winning_cands, key=lambda c: c["utility"])
            glove, cell = best_win_cand["glove"], best_win_cand["cell"]
            best_b_util = best_win_cand["utility"]

    return BoosterDecision(
        should_use=True,
        glove=glove,
        cell=cell,
        reason=f"endgame_win_plan_{len(plan)}",
        booster_utility=best_b_util,
        regular_utility=reg_utility,
        moves_saved=max(best_saved, 1.0),
        realistic_regular_path=False,
        plan_length=len(plan),
        candidates_evaluated=evaluated,
    )
