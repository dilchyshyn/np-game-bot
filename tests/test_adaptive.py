"""Unit and integration tests for adaptive learning, search optimization, and booster strategy."""
from __future__ import annotations

from pathlib import Path

from bot.experience import ExperienceStore
from bot.goal import Goal
from bot.learning import AdaptiveLearner, capture_move_context, verify_outcome
from bot.main import parse_args
from bot.score import (
    DEFAULT_WEIGHTS,
    STRATEGIC_WEIGHTS,
    WeightVector,
    analyze_structure,
    structural_bonus,
)
from bot.search import LAST_STATS, TranspositionTable, adaptive_depth, search_ranked_moves
from bot.solver import (
    BLOCK,
    BOMB,
    ICE,
    ROCKET_H,
    State,
    best_move,
    find_moves,
)
from bot.strategy import evaluate_booster_decision

_TOK = {"R": 0, "Y": 1, "G": 2, "B": 3, "P": 4, "#": BLOCK}


def board(rows: list[str]) -> State:
    t = []
    ov = []
    for line in rows:
        t_row = []
        ov_row = []
        for tok in line.split():
            has_ice = tok.endswith("#") and len(tok) > 1
            base = tok[:-1] if has_ice else tok
            t_row.append(_TOK[base.upper()])
            ov_row.append(ICE if has_ice else 0)
        t.append(t_row)
        ov.append(ov_row)
    return State(t, ov=ov)


def test_weight_vector_clamp_and_serialization():
    base = WeightVector()
    extreme = WeightVector(
        goal_color=99999.0,
        cleared_piece=-50.0,
        create_scale=0.01,
        mobility=500.0,
        structural_scale=10.0,
    ).clamp()
    for name in WeightVector.__dataclass_fields__:
        val = getattr(extreme, name)
        if name == "structural_scale":
            assert 0.0 <= val <= 2.0
        else:
            b = getattr(base, name)
            assert 0.5 * b <= val <= 2.0 * b, f"{name}={val} out of bounds around {b}"

    rt = WeightVector.from_dict(STRATEGIC_WEIGHTS.to_dict())
    assert rt.key() == STRATEGIC_WEIGHTS.key()


def test_board_structure_analysis():
    s1 = board([
        "R R B G Y",
        "G Y R B P",
        "B G Y P R",
        "Y P G R B",
        "P B Y G R",
    ])
    st1 = analyze_structure(s1, Goal(colors=frozenset({0}), left={"red": 5}))
    assert st1.movable_cells == 25

    # Add two adjacent specials and verify adjacent_special_pairs / special_count increase
    s2 = s1.copy()
    s2.t[2][2] = ROCKET_H
    s2.t[2][3] = BOMB
    st2 = analyze_structure(s2, Goal(colors=frozenset({0}), left={"red": 5}))
    assert st2.special_count == 2
    assert st2.adjacent_special_pairs >= 1
    assert structural_bonus(s1, s2, (2, 2), (2, 3), Goal(colors=frozenset({0}), left={"red": 5}), STRATEGIC_WEIGHTS) > 0


def test_transposition_table_and_parallel_equivalence():
    s = board([
        "R R Y B G P",
        "B R G Y P B",
        "G Y R B G Y",
        "P B G R Y P",
        "Y G P Y B R",
        "R P B G R Y",
    ])
    goal = Goal(colors=frozenset({0, 1}), left={"red": 6, "yellow": 6})

    tt = TranspositionTable(max_size=128)
    m_seq = search_ranked_moves(s, goal, depth=2, beam=6, tt=tt, parallel_workers=1)
    assert len(m_seq) > 0
    hits_after_first = LAST_STATS.tt_hits

    # Second call on the same TT must hit cached entries and return identical moves
    m_cached = search_ranked_moves(s, goal, depth=2, beam=6, tt=tt, parallel_workers=1)
    assert LAST_STATS.tt_hits > hits_after_first
    assert [(m.a, m.b, round(m.score, 4)) for m in m_seq] == [(m.a, m.b, round(m.score, 4)) for m in m_cached]

    # Parallel search must produce identical ranking without global state collision
    tt_par = TranspositionTable(max_size=128)
    m_par = search_ranked_moves(s, goal, depth=2, beam=6, tt=tt_par, parallel_workers=2)
    assert [(m.a, m.b) for m in m_seq] == [(m.a, m.b) for m in m_par]


def test_adaptive_depth_scaling():
    s = board([
        "R R Y B G",
        "B R G Y P",
        "G Y R B G",
        "P B G R Y",
        "Y G P Y B",
    ])
    easy_goal = Goal(colors=frozenset({0}), left={"red": 2})
    assert adaptive_depth(s, easy_goal, base_depth=3, moves_left=10, timed=False) == 2

    hard_goal = Goal(colors=frozenset({0}), left={"red": 12})
    assert adaptive_depth(s, hard_goal, base_depth=3, moves_left=5, timed=False) == 3


def test_outcome_verification_does_not_penalize_setup_moves():
    # Setup move: creates a 4-in-a-row special (ROCKET) while targeting ice (so immediate ice progress is 0).
    s = board([
        "R B R R G",
        "Y R G B P",
        "G Y B P R",
        "P G Y R B",
        "B# P G Y R",
    ])
    goal = Goal(ice=True, left={"ice": 1})
    moves = find_moves(s, goal)
    # Find the swap (0,1)<->(1,1) which makes 4 reds in row 0 -> creates a rocket, 0 ice cleared
    setup_move = next(m for m in moves if {m.a, m.b} == {(0, 1), (1, 1)})
    assert setup_move.events.created > 0
    assert setup_move.events.ice == 0

    ctx = capture_move_context(s, goal, setup_move, level_sig=(5, 5), moves_left=10)
    # Simulate actual board after refill
    actual = setup_move.after.copy()
    for r in range(actual.R):
        for c in range(actual.C):
            if actual.t[r][c] < 0 and actual.t[r][c] != BLOCK:
                actual.t[r][c] = (r + c) % 5
    ep = verify_outcome(ctx, actual, goal, moves_left_after=9)
    # Must be classified as successful (created special / setup) despite 0 immediate goal progress!
    assert ep.expected_goal_progress == 0
    assert ep.actual_goal_progress == 0
    assert ep.outcome == "successful"
    assert ep.specials_gained >= 1


def test_outcome_verification_detects_unsuccessful_move():
    s = board([
        "R R B R G",
        "Y G R B P",
        "G Y B P R",
        "P G Y R B",
        "B P G Y R",
    ])
    goal = Goal(colors=frozenset({0}), left={"red": 6})
    m = best_move(s, goal, depth=1)
    assert m is not None
    ctx = capture_move_context(s, goal, m, level_sig=(5, 5), moves_left=8)

    # Construct a degraded post-move board where the goal did not advance (misread/discrepancy)
    # and all combinations are blocked
    bad_after = State([[BLOCK] * 5 for _ in range(5)])
    ep = verify_outcome(ctx, bad_after, goal, moves_left_after=7)
    assert ep.outcome == "unsuccessful"


def test_experience_store_learning_and_rollback(tmp_path: Path):
    store = ExperienceStore(tmp_path / "exp")
    learner = AdaptiveLearner(store=store, learning_rate=0.1, enabled=True)

    s = board([
        "R B R R G",
        "Y R G B P",
        "G Y B P R",
        "P G Y R B",
        "B# P G Y R",
    ])
    goal = Goal(ice=True, left={"ice": 1})
    moves = find_moves(s, goal, weights=learner.weights)
    setup_move = next(m for m in moves if {m.a, m.b} == {(0, 1), (1, 1)})

    ctx = capture_move_context(s, goal, setup_move, level_sig=(5, 5), moves_left=10)
    actual = setup_move.after.copy()
    for r in range(actual.R):
        for c in range(actual.C):
            if actual.t[r][c] < 0 and actual.t[r][c] != BLOCK:
                actual.t[r][c] = (r + c) % 5
    ep = verify_outcome(ctx, actual, goal, moves_left_after=9)
    updated_w = learner.update_from_episode(ep)

    assert store.summary_stats()["total_episodes"] == 1
    assert store.summary_stats()["outcomes"]["successful"] == 1
    # Special creation weight should have increased after a successful special-creating setup move
    assert updated_w.create_scale > DEFAULT_WEIGHTS.create_scale

    # Query similar state and verify experience adjustment boosts the successful move
    sim = store.query_similar(s, goal, moves_left=10)
    assert len(sim) == 1
    adjusted = learner.adjust_moves_with_experience(s, goal, moves, level_sig=(5, 5), moves_left=10)
    adj_setup = next(m for m in adjusted if {m.a, m.b} == {(0, 1), (1, 1)})
    assert adj_setup.score > setup_move.score

    # Test rollback to step 0
    restored = store.restore_weights(0)
    assert restored.key() == DEFAULT_WEIGHTS.key()


def test_booster_strategy_suppresses_unnecessary_gloves():
    # Board where a regular move immediately wins the level
    s = board([
        "R R B R G",
        "Y G R B P",
        "G Y B P R",
        "P G Y R B",
        "B P G Y R",
    ])
    goal = Goal(colors=frozenset({0}), left={"red": 3})
    reg = best_move(s, goal, depth=1, moves_left=2)
    assert reg is not None and reg.wins

    counts = {"hook": 3, "jab": 3, "uppercut": 3}
    dec = evaluate_booster_decision(
        s, goal, counts, regular_move=reg, moves_left=2, timed=False, stuck_count=0
    )
    assert not dec.should_use
    assert dec.suppressed_unnecessary


def test_booster_strategy_suppresses_when_regular_moves_win_in_2_steps():
    # Board where 1st move doesn't win immediately, but 2 regular moves win within moves_left=2
    s = board([
        "R R B R G",
        "Y G R B P",
        "B B Y B P",
        "P G B R Y",
        "G P Y R B",
    ])
    goal = Goal(colors=frozenset({0, 3}), left={"red": 3, "blue": 3})
    reg = best_move(s, goal, depth=2, moves_left=2)
    counts = {"hook": 3, "jab": 3, "uppercut": 3}
    dec = evaluate_booster_decision(
        s, goal, counts, regular_move=reg, moves_left=2, timed=False, stuck_count=0
    )
    assert not dec.should_use
    assert dec.suppressed_unnecessary


def test_booster_strategy_justifies_glove_when_unwinnable_without_it():
    # 1 move left, isolated ice cell that no regular move can reach, but jab/hook can clear it
    s = board([
        "R# G Y B P",
        "G Y B P R",
        "Y B P R G",
        "B P R R G",
        "P R G B R",
    ])
    # Ensure a regular match exists far away at the bottom right, leaving (0,0) ice untouched
    s.t[3][3] = 0
    s.t[3][4] = 0
    s.t[4][2] = 0
    goal = Goal(ice=True, left={"ice": 1})
    reg = best_move(s, goal, depth=1, moves_left=1)
    assert reg is not None and not reg.wins

    counts = {"hook": 2, "jab": 2, "uppercut": 2}
    dec = evaluate_booster_decision(
        s, goal, counts, regular_move=reg, moves_left=1, timed=False, stuck_count=0
    )
    assert dec.should_use
    # Should prefer jab over hook/uppercut because jab has lower cost (320 < 480 < 520)
    assert dec.glove == "jab"
    assert dec.cell == (0, 0)
    assert dec.net_utility > 0


def test_cli_dry_run_default_and_live_flag():
    # Default must have --dry-run enabled
    args_default = parse_args([])
    assert args_default.dry_run is True
    assert args_default.live is False

    # --live enables live execution
    args_live = parse_args(["--live"])
    assert args_live.dry_run is False
    assert args_live.live is True

    # --confirm also enables execution after confirmation
    args_confirm = parse_args(["--confirm"])
    assert args_confirm.dry_run is False
    assert args_confirm.confirm is True

    # Explicit --dry-run overrides --live
    args_both = parse_args(["--live", "--dry-run"])
    assert args_both.dry_run is True


def test_max_cluster_detection_direct_and_cascade():
    from bot.combos import select_best_cluster_or_combo
    # Board with both a plain 3-match (row 4) and a 5-tile horizontal match setup (row 0)
    # Row 0: R R . R R with R below column 2 -> swapping (0, 2) <-> (1, 2) merges a 5-cluster (BALL)!
    s = board([
        "R R Y R R",
        "G B R G P",
        "B G P Y B",
        "Y P B G R",
        "P Y G G Y",
    ])
    # Swap (4, 1) Y with G or make a small match at bottom if needed
    s.t[4][0], s.t[4][1], s.t[3][2] = 4, 4, 4  # simple 3-match swap at bottom (4,2)<->(3,2)
    goal = Goal(ice=True, left={"ice": 10})
    best = select_best_cluster_or_combo(s, goal=goal, moves_left=12)
    assert best is not None
    assert {best.a, best.b} == {(0, 2), (1, 2)}
    assert best.events.direct_cluster == 5
    assert best.events.max_cluster >= 5


def test_boost_to_boost_combo_priority_and_ranking():
    from bot.combos import analyze_move_combo, select_best_cluster_or_combo
    from bot.solver import BALL, ROCKET_V
    # Board with two adjacent boost combos: ROCKET_H+ROCKET_V (top-left) vs BALL+ROCKET (center),
    # plus a plain 3-match at bottom. Target: reds/blocks scattered across the board.
    s = board([
        "R R G B P",
        "Y P B R G",
        "G R R Y P",
        "B Y G P R",
        "P B Y G B",
    ])
    s.t[0][0] = ROCKET_H
    s.t[0][1] = ROCKET_V
    s.t[2][2] = BALL
    s.t[2][3] = BOMB
    # Put blockers near both combos so activation is high-value (not empty air)
    s.t[1][3] = BLOCK
    s.t[3][3] = BLOCK
    goal = Goal(blocks=True, left={"blocks": 4})

    best = select_best_cluster_or_combo(s, goal=goal, moves_left=8)
    assert best is not None
    assert best.events.combo_kind == "BALL+BOMB"
    assert {best.a, best.b} == {(2, 2), (2, 3)}

    # Directly verify combo power ranking: BALL+BOMB > ROCKET+ROCKET
    moves = find_moves(s, goal, weights=STRATEGIC_WEIGHTS)
    m_ball_bomb = next(m for m in moves if {m.a, m.b} == {(2, 2), (2, 3)})
    m_rocket_pair = next(m for m in moves if {m.a, m.b} == {(0, 0), (0, 1)})
    a_bb = analyze_move_combo(s, m_ball_bomb, goal, moves_left=8, legal_moves_count=len(moves))
    a_rr = analyze_move_combo(s, m_rocket_pair, goal, moves_left=8, legal_moves_count=len(moves))
    assert a_bb.combo_score > a_rr.combo_score


def test_context_aware_execution_avoids_wasting_boost():
    from bot.combos import analyze_move_combo
    # Board where GOAL is blue pieces, BOMB sit in top-left with ZERO blues and ZERO obstacles in its 3x3
    s = board([
        "R Y G R P",
        "Y G R Y R",
        "G R Y G P",
        "B B P B G",
        "P G Y R Y",
    ])
    s.t[0][0] = BOMB
    goal = Goal(colors=frozenset({3}), left={"blue": 3})  # blue only at row 3
    moves = find_moves(s, goal, weights=STRATEGIC_WEIGHTS)
    bomb_tap = next(m for m in moves if m.a == (0, 0) and m.b == (0, 0))
    blue_match = next(m for m in moves if {m.a, m.b} == {(3, 2), (3, 3)})

    # With plenty of moves (moves_left=15), tapping BOMB in empty air is flagged wasteful!
    a_dry = analyze_move_combo(s, bomb_tap, goal, moves_left=15, legal_moves_count=10, weights=STRATEGIC_WEIGHTS)
    assert a_dry.wasteful is True
    assert a_dry.context_score < 0

    best_relaxed = search_ranked_moves(s, goal, depth=1, beam=8, moves_left=15, weights=STRATEGIC_WEIGHTS)[0]
    assert {best_relaxed.a, best_relaxed.b} == {blue_match.a, blue_match.b}

    # Under urgent low-moves (moves_left=2), wasteful guard lifts
    a_urgent = analyze_move_combo(s, bomb_tap, goal, moves_left=2, legal_moves_count=10, weights=STRATEGIC_WEIGHTS)
    assert a_urgent.wasteful is False


def test_combo_and_cluster_logged_in_experience_store(tmp_path: Path):
    from bot.solver import BALL
    store = ExperienceStore(tmp_path / "exp_combo")
    learner = AdaptiveLearner(store=store, learning_rate=0.1, enabled=True)

    s = board([
        "R R Y R G",
        "Y G R B P",
        "G Y R P R",
        "P G Y R B",
        "B P G Y R",
    ])
    s.t[1][1] = BALL
    s.t[1][2] = BOMB
    s.t[0][3] = BLOCK
    goal = Goal(blocks=True, left={"blocks": 1})
    moves = find_moves(s, goal, weights=learner.active_weights())
    combo_move = next(m for m in moves if {m.a, m.b} == {(1, 1), (1, 2)})
    assert combo_move.events.combo_kind == "BALL+BOMB"

    ctx = capture_move_context(s, goal, combo_move, level_sig=(5, 5), moves_left=8)
    actual = combo_move.after.copy()
    for r in range(actual.R):
        for c in range(actual.C):
            if actual.t[r][c] < 0 and actual.t[r][c] != BLOCK:
                actual.t[r][c] = (r + c) % 5
    goal_after = Goal(done={"blocks"})
    ep = verify_outcome(ctx, actual, goal_after, moves_left_after=7)
    assert ep.combo_kind == "BALL+BOMB"

    updated = learner.update_from_episode(ep)
    assert updated.combo_priority > DEFAULT_WEIGHTS.combo_priority

    # Verify reload from disk preserves combo_kind and predicted_max_cluster
    reloaded = ExperienceStore(tmp_path / "exp_combo")
    assert len(reloaded.episodes) == 1
    assert reloaded.episodes[0].combo_kind == "BALL+BOMB"
    assert reloaded.weights.combo_priority == updated.combo_priority
