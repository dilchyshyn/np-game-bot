"""State and move evaluation with adaptive weights and structural board features.

Evaluates both immediate move events (`Events`) and the resulting board state (`State`) to
reward moves that:
  - progress active goals (colours, ice, jelly, blockers, drop items);
  - create and combine special pieces;
  - preserve or increase board mobility (available follow-up moves and future combinations);
  - unlock access to obstructed areas and adjacent objectives;
  - trigger deeper cascades by clearing lower rows when appropriate.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .solver import Cell, Events, Goal, State

COLORS = ("red", "yellow", "green", "blue", "purple")
BLOCK = -1
CONE = 8
ICE = 1
ICE2 = 4
CAGE = 2
ROCKET_H, ROCKET_V, PROP, BOMB, BALL = 10, 11, 12, 13, 14


@dataclass
class WeightVector:
    """Adaptive heuristic weights for move and state evaluation.

    All weights default to 1.0x multipliers over the proven baseline values so that with
    default weights the evaluator is 100% consistent with the reference solver, while
    learning can smoothly adjust individual strategic priorities within safe bounds.
    """
    goal_color: float = 100.0
    goal_ice: float = 100.0
    non_goal_ice: float = 15.0
    goal_jelly: float = 100.0
    goal_blocks: float = 100.0
    partial_block_hit: float = 40.0
    ice_blocker_hit: float = 60.0
    plain_blocker_hit: float = 25.0
    cage_hit: float = 15.0
    activate_special: float = 180.0
    create_scale: float = 1.0
    fly_goal: float = 100.0
    fly_plain: float = 30.0
    drop_collect: float = 300.0
    drop_sink: float = 40.0
    cleared_piece: float = 1.0
    future_discount: float = 0.5
    # Structural multi-step planning weights (board quality & future opportunities)
    structural_scale: float = 0.0     # 0.0 in legacy mode; enabled in strategic / adaptive mode
    potential_combo: float = 6.0      # value per available special-creating or high-value follow-up
    mobility: float = 1.5             # value per legal follow-up move (avoids dead boards)
    special_synergy: float = 35.0     # adjacent special-special pairs ready to combo
    objective_access: float = 8.0     # newly exposed faces adjacent to blockers/ice/cages/jelly
    cascade_depth: float = 1.2        # bonus for clearing lower rows that induce larger cascades
    # Cluster generation & boost-to-boost combo heuristics
    cluster_bonus: float = 25.0       # bonus per extra tile above 3 in max matched/cascade cluster
    combo_priority: float = 1.0       # multiplier for boost-to-boost combo preference
    waste_penalty: float = 140.0      # penalty for firing a strong boost/combo with zero target value
    jelly_potential_scale: float = 1.0  # multiplier on Session 8 `jelly_potential` difference

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, float]) -> "WeightVector":
        known = {f for f in cls.__dataclass_fields__}
        filtered = {k: float(v) for k, v in data.items() if k in known}
        return cls(**filtered)

    def copy(self) -> "WeightVector":
        return WeightVector(**self.to_dict())

    def key(self) -> tuple[float, ...]:
        return tuple(round(getattr(self, f), 4) for f in self.__dataclass_fields__)

    def clamp(self) -> "WeightVector":
        """Keep all learned weights within safe, interpretable bounds around baseline priors."""
        base = WeightVector()
        for name in self.__dataclass_fields__:
            if name == "structural_scale":
                self.structural_scale = max(0.0, min(2.0, self.structural_scale))
                continue
            b = getattr(base, name)
            val = getattr(self, name)
            setattr(self, name, max(0.5 * b, min(2.0 * b, val)))
        return self


DEFAULT_WEIGHTS = WeightVector()
STRATEGIC_WEIGHTS = WeightVector(structural_scale=1.0)


def evaluate_events(ev: "Events", g: "Goal", final: bool = False,
                    weights: WeightVector | None = None) -> float:
    """Immediate move value from simulated `Events` and active `Goal`."""
    w = weights or DEFAULT_WEIGHTS
    any_goal = g.known()
    v = w.cleared_piece * float(ev.cleared)
    left = g.left

    def cap(name: str, n: int) -> int:
        return min(n, left[name]) if name in left else n

    v += w.goal_color * sum(cap(COLORS[c], ev.colors[c]) for c in g.colors)
    v += (w.goal_ice if g.ice or not any_goal else w.non_goal_ice) * (cap("ice", ev.ice) if g.ice else ev.ice)
    v += (w.goal_jelly if g.jelly or not any_goal else 0.0) * (cap("jelly", ev.jelly) if g.jelly else ev.jelly)
    if g.blocks:
        v += w.goal_blocks * cap("blocks", ev.broken) + w.partial_block_hit * (ev.hits - ev.broken - ev.cones)
    else:
        v += (w.ice_blocker_hit if g.ice else w.plain_blocker_hit) * ev.hits
    v += w.cage_hit * ev.cage
    v += (0.0 if final else w.create_scale * ev.created) + w.activate_special * ev.activated
    v += (w.fly_goal if any_goal else w.fly_plain) * ev.fly + ev.bonus
    if g.drop:
        v += w.drop_collect * ev.drop + w.drop_sink * ev.sink
    return v


@dataclass
class BoardStructure:
    """Structural metrics of a board state used for multi-step planning and outcome verification."""
    movable_cells: int = 0
    special_count: int = 0
    adjacent_special_pairs: int = 0
    blocker_count: int = 0
    cage_count: int = 0
    ice_units: int = 0
    uncovered_jelly: int = 0
    accessible_targets: int = 0       # objective cells (blockers, cages, ice, jelly border) adjacent to movable pieces
    potential_matches: int = 0        # fast count of local swap opportunities


def analyze_structure(s: "State", goal: "Goal | None" = None) -> BoardStructure:
    """Fast O(R*C) structural analysis of board state `s` without full cascade simulations."""
    R, C = s.R, s.C
    t, ov, jelly = s.t, s.ov, s.jelly
    movable = 0
    specials = 0
    adj_specials = 0
    blockers = 0
    cages = 0
    ice_u = 0
    uncov_jelly = 0
    access = 0

    for r in range(R):
        t_r = t[r]
        ov_r = ov[r]
        j_r = jelly[r]
        for c in range(C):
            v = t_r[c]
            if v is None:
                continue
            o = ov_r[c]
            if o & CAGE:
                cages += 1
            if o & ICE:
                ice_u += 2 if (o & ICE2) else 1
            if v == BLOCK:
                blockers += 1
                if (r, c) in s.iceblocks:
                    ice_u += 1
            elif v >= 0 and not (o & CAGE):
                movable += 1
                if v == 5 or v >= ROCKET_H:
                    specials += 1
                    if c + 1 < C:
                        vr = t_r[c + 1]
                        if (vr == 5 or (vr is not None and vr >= ROCKET_H)) and not (ov_r[c + 1] & CAGE):
                            adj_specials += 1
                    if r + 1 < R:
                        vd = t[r + 1][c]
                        if (vd == 5 or (vd is not None and vd >= ROCKET_H)) and not (ov[r + 1][c] & CAGE):
                            adj_specials += 1
            if not j_r[c] and v != BLOCK and v >= -2:
                uncov_jelly += 1

            # Check whether this cell is a target/obstacle that has an adjacent movable piece
            is_target = (v in (BLOCK, CONE)) or bool(o & (CAGE | ICE)) or (
                goal is not None and goal.jelly and not j_r[c] and v != BLOCK
            )
            if is_target:
                for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                    if 0 <= nr < R and 0 <= nc < C:
                        nv = t[nr][nc]
                        if nv is not None and nv >= 0 and not (ov[nr][nc] & CAGE):
                            if not (goal is not None and goal.jelly and not j_r[c] and not jelly[nr][nc]):
                                access += 1
                                break

    return BoardStructure(
        movable_cells=movable,
        special_count=specials,
        adjacent_special_pairs=adj_specials,
        blocker_count=blockers,
        cage_count=cages,
        ice_units=ice_u,
        uncovered_jelly=uncov_jelly,
        accessible_targets=access,
    )


def structural_bonus(before: "State", after: "State", a: "Cell", b: "Cell",
                     goal: "Goal", weights: WeightVector | None = None,
                     next_moves_count: int = 0) -> float:
    """Computes strategic multi-step bonus for transitioning from `before` to `after`."""
    w = weights or DEFAULT_WEIGHTS
    if w.structural_scale <= 0.0:
        return 0.0
    st_before = analyze_structure(before, goal)
    st_after = analyze_structure(after, goal)

    score = 0.0
    # 1. Special synergy: reward aligning two specials next to each other
    if st_after.adjacent_special_pairs > st_before.adjacent_special_pairs:
        score += w.special_synergy * (st_after.adjacent_special_pairs - st_before.adjacent_special_pairs)

    # 2. Unlocking access to objectives / blockers / jelly border
    access_gain = st_after.accessible_targets - st_before.accessible_targets
    if access_gain > 0:
        score += w.objective_access * access_gain

    # 3. Board mobility (avoid moves that leave the board with very few options)
    if next_moves_count > 0:
        score += w.mobility * min(next_moves_count, 12)

    # 4. Cascade potential: moves lower on the board drop more columns
    mean_row = 0.5 * (a[0] + b[0])
    if before.R > 1:
        score += w.cascade_depth * (mean_row / (before.R - 1))

    return w.structural_scale * score
