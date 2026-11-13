from bot.solver import (BALL, BLOCK, BOMB, CAGE, CONE, EMPTY, ICE, ROCKET_H, ROCKET_V, SPECIAL, UNKNOWN, Goal, State,
                        best_move, find_moves, gravity, simulate)

N = None  # поза полем
R, Y, G, B, P = range(5)


def pairs(s):
    return {(m.a, m.b) for m in find_moves(s)}


def test_simple_match_and_no_duplicates():
    s = State([[R, R, Y, R],
               [G, B, P, Y]])
    assert pairs(s) == {((0, 2), (0, 3))}


def test_hole_breaks_run_and_cannot_be_swapped_into():
    s = State([[R, R, N, R],
               [G, B, R, Y]])
    assert find_moves(s) == []


def test_block_breaks_run():
    s = State([[R, R, BLOCK, R],
               [G, B, R, Y],
               [Y, G, B, P]])
    assert find_moves(s) == []


def test_square_2x2_is_a_match():
    s = State([[R, R, G],
               [R, Y, R],
               [G, B, P]])
    assert ((1, 1), (1, 2)) in pairs(s)


def test_ice_is_floor_layer_and_cage_locks():
    ov = [[0, ICE, 0, 0],
          [0, 0, 0, 0]]
    s = State([[R, R, Y, R],
               [G, B, P, Y]], ov=ov)
    res = simulate(s, (0, 2), (0, 3))
    assert res and res[1].ice == 1                     # ice broken by the match
    assert s.movable(0, 1)                             # iced piece can still be swapped
    caged = State([[R, Y, R, R], [G, B, P, Y]], ov=[[0, CAGE, 0, 0], [0, 0, 0, 0]])
    assert not caged.movable(0, 1)
    assert find_moves(caged) == []                     # the only match needs the caged piece to move


def test_jelly_spreads_over_whole_match():
    jelly = [[True, False, False, False],
             [False, False, False, False]]
    s = State([[R, R, Y, R],
               [G, B, P, Y]], jelly=jelly)
    after, ev = simulate(s, (0, 2), (0, 3))
    assert ev.jelly == 2
    assert after.jelly[0][:3] == [True, True, True]


def test_match_damages_adjacent_blocks_and_ice_block_counts_as_ice():
    s = State([[R, R, Y, R],
               [BLOCK, BLOCK, P, Y]], hp=[[0, 0, 0, 0], [1, 2, 0, 0]], iceblocks={(1, 0)})
    after, ev = simulate(s, (0, 2), (0, 3))
    assert ev.hits == 2 and ev.ice == 1
    assert after.hp[1][1] == 1 and after.t[1][1] == BLOCK   # міцний блок лише надбито


def test_gravity_stops_at_blocks_and_refills_unknown():
    s = State([[R, G],
               [BLOCK, EMPTY],
               [EMPTY, EMPTY]])
    gravity(s)
    assert [row[0] for row in s.t] == [R, BLOCK, EMPTY]     # під блокером лишилось порожньо
    assert [row[1] for row in s.t] == [UNKNOWN, UNKNOWN, G]


def test_gravity_respects_islands():
    s = State([[R], [N], [EMPTY]])
    gravity(s)
    assert s.t[0][0] == R and s.t[2][0] == UNKNOWN          # крізь дірку фігурка не падає


def test_line_of_four_creates_special():
    s = State([[R, R, Y, R, R],
               [G, B, R, Y, G]])
    after, ev = simulate(s, (0, 2), (1, 2))
    assert ev.created > 0
    assert sum(v == BALL for row in after.t for v in row) == 1        # five in a row


def test_special_can_be_activated_by_swap():
    s = State([[SPECIAL, R, G],
               [B, Y, P]])
    assert ((0, 0), (0, 1)) in pairs(s)


def test_goal_decides_between_moves():
    s = State([[R, R, Y, R, G, B],
               [P, P, B, P, Y, G],
               [G, Y, G, B, P, Y]])
    reds = best_move(s, Goal(colors={R}), depth=1)
    purples = best_move(s, Goal(colors={P}), depth=1)
    assert (reds.a, reds.b) == ((0, 2), (0, 3))
    assert (purples.a, purples.b) == ((1, 2), (1, 3))


def test_ice_goal_prefers_ice_over_plain_match():
    t = [[R, R, Y, R, G, G],
         [G, B, R, P, B, Y],
         [P, P, G, P, Y, B]]
    ov = [[0] * 6, [0] * 6, [ICE, 0, 0, 0, 0, 0]]
    m = best_move(State(t, ov=ov), Goal(ice=True), depth=1)
    assert {m.a, m.b} == {(2, 2), (2, 3)}                   # три фіолетові з льодом
    m = best_move(State(t, ov=ov), Goal(colors={R}), depth=1)
    assert {m.a, m.b} == {(0, 2), (1, 2)}


def test_lookahead_prefers_move_that_sets_up_goal():
    # обидва перші ходи нічого не дають цілі, але лише після жовтого (ряд 0)
    # червона фігурка падає і відкриває збіг із замороженою
    t = [[Y, Y, R, Y],
         [G, B, P, G],
         [R, R, G, R],
         [B, B, P, B],
         [G, P, B, G]]
    ov = [[0] * 4, [0] * 4, [0, ICE, 0, 0], [0] * 4, [0] * 4]
    s = State(t, ov=ov)
    shallow = best_move(s, Goal(ice=True), depth=1)
    deep = best_move(s, Goal(ice=True), depth=2)
    assert deep.score >= shallow.score
    assert deep.score >= deep.value


def test_exclude_skips_rejected_moves():
    s = State([[R, R, Y, R],
               [G, B, P, Y]])
    assert best_move(s, exclude={((0, 2), (0, 3))}) is None


def test_ice_stays_in_cell_when_piece_falls_away():
    s = State([[Y, G],
               [R, B],
               [EMPTY, P]], ov=[[0, 0], [ICE, 0], [0, 0]])
    gravity(s)
    assert s.t[2][0] == R and s.t[1][0] == Y           # pieces fell...
    assert s.ov[1][0] == ICE and s.ov[2][0] == 0       # ...the ice did not


def test_caged_piece_holds_its_column():
    s = State([[Y], [R], [EMPTY]], ov=[[0], [CAGE], [0]])
    gravity(s)
    assert [row[0] for row in s.t] == [Y, R, EMPTY]


def test_rocket_clears_its_row_and_can_be_tapped():
    s = State([[G, B, Y, P],
               [R, ROCKET_H, G, B],
               [Y, G, B, R]])
    after, ev = simulate(s, (1, 1), (1, 1))                 # tap
    assert ev.cleared == 3 and after.t[2] == [Y, G, B, R]
    after, ev = simulate(s, (1, 1), (0, 1))                 # swap up: fires in row 0
    assert ev.cleared == 3 and after.t[2] == [Y, G, B, R]


def test_bomb_is_3x3_and_chains_into_a_rocket():
    s = State([[G, B, Y, P, R],
               [R, BOMB, G, B, Y],
               [Y, G, ROCKET_V, R, P],
               [B, Y, P, G, B]])
    after, ev = simulate(s, (1, 1), (1, 1))
    # 3x3 around (1,1) minus the bomb and the rocket = 7 pieces, the rocket then takes (3,2)
    assert ev.cleared == 8


def test_two_bombs_clear_7x7_and_blast_spreads_jelly():
    # bot recording 2026-11-12 (npgame_bot_20261112_013204, 8.75 s): bomb+bomb cleared 7x7 around the target
    t = [[(r * 2 + c * 3) % 5 for c in range(10)] for r in range(9)]
    t[4][4], t[4][5] = BOMB, BOMB
    jelly = [[False] * 10 for _ in range(9)]
    jelly[4][5] = True
    after, ev = simulate(State(t, jelly=jelly), (4, 4), (4, 5))
    assert ev.cleared == 47 and ev.jelly == 48               # 7x7 around (4,5), one cell had jelly
    assert all(after.t[r][c] == t[r][c] for r in range(9) for c in (0, 1, 9))   # columns outside the blast


def test_cone_swaps_like_a_piece_never_matches_and_breaks_on_one_hit():
    A = CONE
    s = State([[R, R, A, R],
               [G, B, P, Y],
               [A, A, Y, A]])
    # the cone can be swapped away to complete the red line; three cones in a row are no match
    assert pairs(s) == {((0, 2), (0, 3))}
    after, ev = simulate(s, (0, 2), (0, 3))
    assert ev.colors[R] == 3 and ev.cones == 1     # the cone lands next to the match and breaks
    # a match next to a cone removes it
    s = State([[A, Y, P],
               [R, R, B],
               [G, B, R]])
    after, ev = simulate(s, (1, 2), (2, 2))
    assert ev.cones == 1


def test_no_swap_across_a_wall():
    s = State([[R, R, Y, R],
               [G, B, P, Y]], walls={frozenset(((0, 2), (0, 3)))})
    assert pairs(s) == set()


def test_portal_feeds_the_lower_island():
    # upper island = column 0 (rows 0-1), lower island = column 1 (rows 2-4); portal (1,0) -> (2,1)
    s = State([[Y, N],
               [P, N],
               [N, R],
               [N, R],
               [N, G]], portals={(1, 0): (2, 1)})
    s.t[4][1] = EMPTY
    gravity(s)
    assert [s.t[r][1] for r in (2, 3, 4)] == [P, R, R]       # P came through the portal
    assert [s.t[r][0] for r in (0, 1)] == [UNKNOWN, Y]      # the upper island refills from the top


def test_goal_units_beyond_the_badge_count_are_worthless():
    s = State([[R, R, Y, R, R],
               [G, B, R, P, Y]])
    full = Goal(colors={R, G})
    nearly = Goal(colors={R, G}, left={"red": 1, "green": 5})       # green keeps the level unfinished
    m_full = best_move(s, full, depth=1)
    m_near = best_move(s, nearly, depth=1)
    assert m_full.score > m_near.score and not m_near.wins


def test_gloves_clear_row_cell_column_without_a_move():
    from bot.solver import apply_glove, best_glove
    s = State([[R, Y, G, B],
               [P, R, Y, G],
               [B, G, R, Y]], ov=[[0, 0, 0, 0], [ICE, ICE, 0, ICE], [0, 0, 0, 0]])
    _, ev = apply_glove(s, "hook", (1, 2))
    assert ev.ice == 3 and ev.cleared == 4
    _, ev = apply_glove(s, "jab", (1, 0))
    assert ev.ice == 1 and ev.cleared == 1
    _, ev = apply_glove(s, "uppercut", (0, 3))
    assert ev.ice == 1 and ev.cleared == 3
    g = Goal(ice=True, left={"ice": 3})
    glove, cell, _, ev = best_glove(s, g, {"hook": 1, "jab": 2, "uppercut": 0})
    assert glove == "hook" and cell[0] == 1
    assert best_glove(s, g, {"hook": 0, "jab": 0, "uppercut": 0}) is None


def test_glove_spreads_jelly_only_from_a_jelly_cell():
    from bot.solver import apply_glove
    s = State([[R, Y, G, B]], jelly=[[True, False, False, False]])
    assert apply_glove(s, "hook", (0, 0))[1].jelly == 3
    assert apply_glove(s, "hook", (0, 2))[1].jelly == 0


def test_last_move_takes_goal_units_over_making_a_special():
    # (0,2)<->(1,2) makes five blue in a row (a ball, no goal units); (3,2)<->(2,2) clears 3 red
    s = State([[B, B, Y, B, B],
               [G, P, B, G, P],
               [Y, G, R, P, G],
               [R, R, P, Y, G]])
    g = Goal(colors={R, Y}, left={"red": 1, "yellow": 9})            # yellow keeps the level unfinished
    assert best_move(s, g, depth=1).events.created > 0               # normally the ball is worth more
    last = best_move(s, g, depth=3, moves_left=1)
    assert last.events.colors[R] == 3 and last.events.created == 0


def test_winning_move_beats_everything_and_goal_shrinks_in_lookahead():
    s = State([[R, R, Y, R, G],
               [G, B, R, P, Y]])
    g = Goal(colors={R}, left={"red": 3})
    m = best_move(s, g, depth=3)
    assert m.wins and m.events.colors[R] >= 3
    assert not g.after(m.events).known() and g.left == {"red": 3}       # the original goal is untouched


def test_blocks_goal_counts_destroyed_blockers_not_hits():
    s = State([[R, R, Y, R],
               [G, B, BLOCK, Y],
               [Y, G, B, P]], hp=[[0, 0, 0, 0], [0, 0, 2, 0], [0, 0, 0, 0]])
    after, ev = simulate(s, (0, 2), (0, 3))
    assert ev.hits == 1 and ev.broken == 0 and after.hp[1][2] == 1


def test_glove_plan_only_when_it_wins():
    from bot.solver import glove_plan
    s = State([[R, Y, G, B],
               [P, R, Y, G],
               [B, G, R, Y]], ov=[[0, 0, 0, 0], [ICE, ICE, 0, ICE], [0, 0, 0, 0]])
    counts = {"hook": 1, "jab": 0, "uppercut": 0}
    assert glove_plan(s, Goal(ice=True, left={"ice": 3}), counts) == [("hook", (1, 0))]
    assert glove_plan(s, Goal(ice=True, left={"ice": 9}), counts) is None      # still lost: keep the glove
    assert glove_plan(s, Goal(ice=True), counts) is None                        # count unknown: keep it


def test_glove_sets_up_a_combo_that_wins():
    # rocket above a stone, bomb below it; ice to break at the far right of rows 2 and 3.
    # Nothing wins in one move, but a jab on the stone drops the rocket onto the bomb's
    # neighbour, and rocket + bomb (three rows and three columns) reaches both ice cells.
    from bot.solver import glove_plan
    I = ICE
    s = State([[Y, ROCKET_H, P, G, B],
               [G, BLOCK, B, P, Y],
               [P, BOMB, Y, B, G],
               [B, G, P, Y, B]],
              ov=[[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, I], [0, 0, 0, 0, I]])
    g = Goal(ice=True, left={"ice": 2})
    assert best_move(s, g, depth=1, moves_left=1).wins is False
    assert glove_plan(s, g, {"hook": 0, "jab": 1, "uppercut": 0}) == [("jab", (1, 1))]
    assert glove_plan(s, g, {"hook": 0, "jab": 0, "uppercut": 0}) is None


def test_propeller_flies_to_the_last_cell_without_jelly():
    from bot.solver import PROP
    J = [[True] * 5 for _ in range(4)]
    J[3][4] = False                                    # the one cell the goal still needs
    s = State([[Y, PROP, G, B, P],
               [G, P, B, Y, R],
               [P, Y, R, G, B],
               [B, G, Y, R, G]], jelly=J)
    g = Goal(jelly=True, left={"jelly": 1})
    m = best_move(s, g, depth=1, moves_left=1)
    assert m.wins and (0, 1) in (m.a, m.b)            # the propeller goes off and flies to (3, 4)
    assert m.after.jelly[3][4]


def test_special_cannot_swap_with_item():
    # user (2026-11-12): the bot asked to swap a propeller with the NP item; the game refuses it
    from bot.solver import ITEM, PROP
    s = State([[0, 1, 2], [ITEM, PROP, 1], [2, 0, 1]])
    assert simulate(s, (1, 0), (1, 1)) is None
    assert simulate(s, (1, 1), (1, 0)) is None
    assert simulate(s, (1, 1), (1, 1)) is not None          # tapping the propeller still works


def _mc_board():
    """Diagonal stripes (no match anywhere) plus two ways to line up three purples."""
    t = [[(r * 3 + c) % 4 for c in range(6)] for r in range(6)]
    t[5][0] = t[5][1] = t[4][2] = 4          # swap (4,2)-(5,2): bottom row 4 4 4
    t[0][0] = t[0][1] = t[1][2] = 4          # swap (0,2)-(1,2): top row 4 4 4
    return State(t)


def test_monte_carlo_refills_are_random_colours_and_respect_the_budget():
    import time
    from bot import solver
    from bot.solver import mc_best_move
    s = _mc_board()
    assert len(find_moves(s)) >= 2
    start = time.monotonic()
    m = mc_best_move(s, Goal(), depth=2, beam=4, budget=0.3, seed=1)
    assert m is not None and m.samples >= 2
    assert time.monotonic() - start < 1.5
    assert solver._REFILL is None                              # the plain search stays deterministic
    assert UNKNOWN in [v for row in simulate(s, m.a, m.b)[0].t for v in row]


def test_monte_carlo_returns_a_sure_win_at_once():
    from bot.solver import mc_best_move
    g = Goal(colors={4}, left={"purple": 3})
    m = mc_best_move(_mc_board(), g, depth=2, beam=4, moves_left=5, budget=5.0)
    assert m.wins and m.samples == 0


def test_two_balls_clear_the_board_but_spread_jelly_cautiously():
    # video 2026-11-12: ball+ball emptied all 81 cells, jelly reached only 13 of 27 uncovered cells
    t = [[(r * 3 + c) % 4 for c in range(6)] for r in range(6)]
    t[5][0], t[5][1] = BALL, BALL
    jelly = [[False] * 6 for _ in range(6)]
    jelly[5][1] = True
    after, ev = simulate(State(t, jelly=jelly), (5, 0), (5, 1))
    assert ev.cleared == 34                                   # every coloured piece is gone
    assert 0 < ev.jelly < 34                                  # but jelly does not cover the board
    assert ev.jelly == max(sum(row.count(c) for row in t) for c in range(4))


def _snake_flow():
    """Like the 2026-11-12 level: rows 0-1 run right, column 3 runs down, rows 3-4 run left and
    leave the board at the left edge (row 2 holds only the passage cell (2, 3))."""
    t = [[0, 1, 2, 3], [1, 2, 3, 0], [N, N, N, 1], [2, 3, 0, 1], [3, 0, 1, 2]]
    flow = {}
    for r in range(5):
        for c in range(4):
            if t[r][c] is None:
                continue
            flow[(r, c)] = (0, 1) if r < 2 and c < 3 else (1, 0) if c == 3 and r < 3 else (0, -1)
    return t, flow


def test_flow_gravity_runs_along_the_snake_and_refills_at_its_start():
    from bot.solver import gravity
    t, flow = _snake_flow()
    s = State(t, flow=flow)
    s.t[4][1] = EMPTY                          # a hole in the bottom row: its right neighbour slides in
    gravity(s)
    assert s.t[4][1] == 1 and s.t[4][2] == 2   # the row slides left into the hole
    assert s.t[4][3] == UNKNOWN                # (4,3) has no predecessor: a new piece enters there
    assert s.t[4][0] == 3                      # pieces left of the hole stay
    s.t[1][3] = EMPTY                          # a hole in the passage: the top rows run along the snake
    gravity(s)
    # (1,3) is fed from above first (the predecessor in line), then row 0 slides right into (0,3)
    assert s.t[1][3] == 3 and s.t[0][3] == 2 and s.t[0][1] == 0 and s.t[0][0] == UNKNOWN


def test_flow_item_leaves_at_the_exit_and_progress_counts_steps():
    from bot.solver import ITEM
    t, flow = _snake_flow()
    t[3][1], t[3][0] = ITEM, 2
    t[2][3], t[1][3], t[4][3] = 3, 3, 0
    s = State(t, flow=flow)
    # removing the piece left of the item lets it slide to the exit cell (3,0) and leave the board
    s.t[3][0] = EMPTY
    from bot.solver import Events, _collect_items, _item_depth, gravity
    depth = _item_depth(s)
    gravity(s)
    ev = Events()
    _collect_items(s, ev, depth)
    assert ev.drop == 1


def test_thick_ice_cracks_first_and_a_crate_shields_the_ice():
    # user (level 45): thick ice = 2 hits, a crate on thick ice = 3 (the crate takes the first hit)
    from bot.solver import ICE2
    # row 0: R R Y R  -> swipe (0,2)<->(1,2) makes R R R on row 0
    s = State([[R, R, Y, R], [G, B, R, G]],
              ov=[[ICE | ICE2, CAGE | ICE | ICE2, 0, 0], [0, 0, 0, 0]])
    after, ev = simulate(s, (0, 2), (1, 2))
    assert after.ov[0][0] == ICE                  # thick ice cracked, not gone
    assert after.ov[0][1] == ICE | ICE2           # the crate took the hit, ice untouched
    assert ev.ice == 1


def test_ice_hidden_under_tile():
    """Live loss 2026-11-12: badge 3, two iced cells visible, the third under a white tile. With the
    hidden ice known, a jab on the tile + the last move win; without it the bot saw no rescue."""
    import cv2
    from pathlib import Path
    from bot.boosters import read_counts
    from bot.classify import classify_cells
    from bot.config import load_config
    from bot.digits import read_counter
    from bot.goal import read_goal
    from bot.grid import detect_grid
    from bot.solver import ICE, glove_plan, reconcile_ice
    cfg = load_config()
    im = cv2.imread(str(Path(__file__).parent / "data" / "ice_under_tile.png"))
    g = detect_grid(im, cfg)
    st, goal = classify_cells(im, g, cfg), read_goal(im, cfg)
    assert goal.left == {"ice": 3}
    assert reconcile_ice(st, goal) == 1 and st.ov[4][8] & ICE
    plan = glove_plan(st, goal, {k: v or 0 for k, v in read_counts(im).items()},
                      moves_left=read_counter(im, False), width=6)
    assert plan, "gloves + the last move should win"


def test_special_cannot_swap_with_cone():
    # live 2026-11-12: the game ignored a ball↔cone swipe twice (move counter kept)
    s = State([[0, 1, 2], [3, CONE, BALL], [2, 1, 0]])
    from bot.solver import simulate
    assert simulate(s, (1, 1), (1, 2)) is None
    assert simulate(s, (1, 2), (1, 1)) is None


def test_jelly_hidden_under_specials_by_badge_count():
    # level 46: a rocket's sprite hides the jelly rim, its cell looked uncovered; the badge says
    # only one cell is left → the rocket cell counts as covered, no false "this move wins"
    from bot.solver import reconcile_jelly
    J = [[True] * 4 for _ in range(3)]
    J[0][0] = J[2][3] = False                          # (0, 0) rocket, (2, 3) really uncovered
    s = State([[ROCKET_H, Y, G, B],
               [G, B, Y, R],
               [P, Y, R, G]], jelly=J)
    assert reconcile_jelly(s, Goal(jelly=True, left={"jelly": 1})) == 1
    assert s.nojelly == {(0, 0)} and not s.jelly[2][3]
    J2 = [row[:] for row in J]
    s2 = State([row[:] for row in s.t], jelly=J2)
    assert reconcile_jelly(s2, Goal(jelly=True, left={"jelly": 2})) == 0   # counts agree: untouched


def test_portal_ring_is_refilled_not_circled():
    # two columns whose exits feed each other's tops: no refill anywhere, a piece used to circle
    # until gravity()'s pass cap and stay hanging mid-column
    from bot.solver import _portal_feeds
    E = EMPTY
    s = State([[R, E], [E, E], [E, Y], [E, E]])
    s.portals = {(3, 0): (0, 1), (3, 1): (0, 0)}
    assert len(_portal_feeds(s)) == 1
    gravity(s)
    assert EMPTY not in s.t[0] + s.t[1] + s.t[2] + s.t[3]
    assert s.t[3][0] == R or s.t[3][1] == R             # pieces rest at the bottom
    s1 = State([[R], [E], [E], [E]])
    s1.portals = {(3, 0): (0, 0)}                       # a column feeding itself
    gravity(s1)
    assert [row[0] for row in s1.t] == [UNKNOWN, UNKNOWN, UNKNOWN, R]


def test_propeller_prefers_a_plain_goal_cell_to_a_special():
    # run_20261112_180943 moves 17-18: the game's propeller parts covered plain jelly cells, never
    # set off a special that merely looked uncovered (the simulator did, and chained)
    from bot.solver import PROP, _target_worth
    J = [[True] * 4 for _ in range(3)]
    J[2][0] = J[2][3] = False
    s = State([[Y, G, B, P],
               [G, B, Y, R],
               [PROP, Y, R, G]], jelly=J)
    g = Goal(jelly=True, left={"jelly": 2})
    assert _target_worth(s, 2, 3, True, g) > _target_worth(s, 2, 0, True, g) > 0
    assert _target_worth(s, 0, 1, True, Goal(colors={1})) == 1.0 < _target_worth(s, 2, 0, True, Goal(colors={1}))


def test_win_not_claimed_when_it_depends_on_where_the_propeller_flies():
    # two uncovered cells far apart, the propeller has 2 parts: it covers both whichever tie it
    # picks, so the re-check keeps the claim; with 3 uncovered cells no claim
    from bot.solver import PROP
    J = [[True] * 5 for _ in range(4)]
    J[3][0] = J[0][4] = False
    rows = [[Y, PROP, G, B, P],
            [G, P, B, Y, R],
            [P, Y, R, G, B],
            [B, G, Y, R, G]]
    s = State([r[:] for r in rows], jelly=[r[:] for r in J])
    m = best_move(s, Goal(jelly=True, left={"jelly": 2}), depth=1, moves_left=1)
    assert m.wins
    J[3][4] = False
    s = State([r[:] for r in rows], jelly=J)
    m = best_move(s, Goal(jelly=True, left={"jelly": 3}), depth=1, moves_left=1)
    assert not m.wins


def test_jelly_surplus_matched_by_group_size_and_no_phantom_spread():
    # level 65 (2026-11-13): 5 grated 3-hit tiles = surplus 5; the old rule marked a caged rocket
    # "covered", and its simulated blast spread phantom jelly for 28 moves
    from bot.solver import reconcile_jelly, simulate
    J = [[False] * 4 for _ in range(4)]
    J[3][0] = True
    t = [[ROCKET_H, Y, G, B],
         [BLOCK, BLOCK, Y, R],
         [P, Y, R, G],
         [G, B, P, Y]]
    hp = [[0, 0, 0, 0], [3, 3, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
    ov = [[CAGE, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
    s = State(t, ov=ov, hp=hp, jelly=J)
    assert reconcile_jelly(s, Goal(jelly=True, left={"jelly": 13})) == 2
    assert s.nojelly == {(1, 0), (1, 1)} and not s.jelly[0][0]
    s.jelly[0][0] = False
    res = simulate(s.copy(), (2, 0), (2, 1))
    assert res is None or res[1].jelly == 0                 # no jelly reachable from those moves
