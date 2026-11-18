"""Регресійні тести розпізнавання на реальних кадрах гри (tests/data/*.png)."""
from pathlib import Path

import cv2
import pytest

from bot.classify import classify_cells
from bot.config import Config
from bot.goal import read_goal
from bot.grid import detect_grid
from bot.solver import (BALL, BLOCK, BOMB, CAGE, EMPTY, ICE, ITEM, PROP, ROCKET_V, best_move,
                        is_special)

DATA = Path(__file__).parent / "data"
L = "RYGBP"


def load(name):
    path = DATA / name
    if not path.exists():
        pytest.skip(f"немає {path}")
    img = cv2.imread(str(path))
    cfg = Config()
    grid = detect_grid(img, cfg)
    assert grid is not None
    return img, cfg, grid, classify_cells(img, grid, cfg)


def text(s):
    rows = []
    for r in range(s.R):
        row = []
        for c in range(s.C):
            v = s.t[r][c]
            ch = ("." if v is None else "_" if v == EMPTY else "#" if v == BLOCK else "S" if is_special(v)
                  else "N" if v == ITEM else L[v])
            ch += "i" if s.ov[r][c] & ICE else "c" if s.ov[r][c] & CAGE else ""
            ch += "~" if s.jelly[r][c] else ""
            row.append(ch)
        rows.append(" ".join(row))
    return rows


def test_level9_stones_ice_and_irregular_shape():
    img, cfg, grid, s = load("level9.png")
    assert abs(grid.pitch - 89) < 1.5
    assert text(s) == [
        ". R P . . . Y P .",
        "Y G Y G . G Y G Y",
        "Y R R Gi Yi Pi B G Y",
        "# R Y Pi Ri Yi G P #",
        "# G R Y P B Y # #",
        "# # Pi G R Y # # #",
        "# # # # B # # # #",
        "# # # # # # # # #",
        ". # # # # # # # .",
    ]
    assert s.hp[3][0] == 2 and s.hp[4][0] == 1          # смугастий блок міцніший за камінь
    assert (7, 6) in s.iceblocks
    goal = read_goal(img, cfg)
    assert goal.ice and not goal.colors and not goal.jelly
    m = best_move(s, goal, depth=1)
    assert m.events.ice >= 1                             # обраний хід просуває ціль


def test_level17_cages_and_jelly():
    img, cfg, grid, s = load("level17.png")
    rows = text(s)
    assert rows[0] == ". G Yc G . B Bc R ."
    assert rows[5] == "Rc Bc Rc Yc Rc Gc Yc Rc Bc"
    assert rows[6] == "_~ Yc Yc . . B Yc Gc _~"
    goal = read_goal(img, cfg)
    assert goal.jelly and not goal.ice and not goal.colors
    assert best_move(s, goal).events.jelly >= 1


def test_level12_islands_and_specials():
    img, cfg, grid, s = load("level12.png")
    assert abs(grid.pitch - 99) < 1.5
    rows = text(s)
    assert rows[3] == ". S~ . . Y~ R~ S~ G~"
    assert rows[4] == ". . . . . . . ."                 # між островами порожній ряд
    assert read_goal(img, cfg).jelly
    assert best_move(s, read_goal(img, cfg)) is not None


def test_level5_multi_goal():
    img, cfg, grid, s = load("level5.png")
    goal = read_goal(img, cfg)
    assert goal.colors == {0, 2, 3} and goal.ice and not goal.jelly


def test_level1_special_is_not_a_stone():
    img, cfg, grid, s = load("level1.png")
    assert (grid.rows, grid.cols) == (8, 8)
    assert is_special(s.t[2][1])
    assert sum(bool(v & ICE) for row in s.ov for v in row) == 5


def test_dimmed_tutorial_screen_is_not_a_board():
    path = DATA / "tutorial.png"
    if not path.exists():
        pytest.skip("немає кадру")
    assert detect_grid(cv2.imread(str(path)), Config()) is None


def test_cell_center_maps_to_screen_pixels():
    img, cfg, grid, s = load("level9.png")
    assert abs(grid.center(0, 1)[0] - 177) <= 3 and abs(grid.center(0, 1)[1] - 688) <= 3


# --- Android build (1220x2712, light background, board inside a red outline) ---

def cells(grid):
    return sum(map(sum, grid.present))


def test_android_level22_drop_goal_and_item():
    img, cfg, grid, s = load("a_level22.png")
    assert (grid.rows, grid.cols, cells(grid)) == (9, 7, 63)
    rows = text(s)
    assert rows[0] == "Y Y B Rc R Y B"
    assert rows[3] == "G B N R G B Y"
    assert rows[5] == "R G S R R B G"
    assert s.t[5][2] == ROCKET_V
    assert rows[8] == "Bc Bc Y Rc B Gc Rc"
    goal = read_goal(img, cfg)
    assert goal.drop and not goal.colors and not goal.ice and not goal.jelly


def test_android_level23_ice_and_enclosed_hole():
    img, cfg, grid, s = load("a_level23.png")
    assert (grid.rows, grid.cols, cells(grid)) == (9, 9, 72)
    assert text(s) == [
        ". Gi Bi Ri R G P G .",
        "G B G P B B Yi Pi Pi",
        "Y P G R P B P R G",
        "G G Y Y . R Yi Yi Ri",
        "Pi Gi Pi . . . Bi Yi Gi",
        "Bi Y R B . Pi Gi Ri Bi",
        "Pi Bi P G Y B Pi Yi Bi",
        "Yi Yi B B P Pi Yi Ri Ri",
        ". Pi Pi Bi S Pi Gi Bi .",
    ]
    goal = read_goal(img, cfg)
    assert goal.ice and not goal.colors and not goal.jelly and not goal.drop


def test_android_level24_shaped_board_with_notches():
    img, cfg, grid, s = load("a_level24.png")
    assert (grid.rows, grid.cols, cells(grid)) == (9, 11, 76)
    rows = text(s)
    assert rows[0] == ". . G~ B~ G~ Y~ P~ G~ R~ . ."
    assert rows[2] == "Yc Pc R Y R R B Pc Pc Y Bc"
    assert rows[3] == ". G G . P Y Y . G G ."          # notches closed by cages are holes
    assert rows[5] == "P G Y Yc P P S G Y P G"
    assert s.t[5][6] == BOMB
    assert read_goal(img, cfg).jelly


def test_android_level26_pink_blocks():
    img, cfg, grid, s = load("a_level26.png")
    assert (grid.rows, grid.cols, cells(grid)) == (9, 8, 72)
    rows = text(s)
    assert rows[0] == "G G # # # R B G"
    assert rows[3] == "B R R # # B Y R"
    assert rows[7] == "G S R Y~ G~ B Y Y"
    assert sum(v == BLOCK for row in s.t for v in row) == 8
    assert s.t[7][1] != PROP and is_special(s.t[7][1])       # colour ball
    assert read_goal(img, cfg).jelly


def test_walls_between_cells():
    s = load("a_walls.png")[3]
    pairs = sorted(tuple(sorted(w)) for w in s.walls)
    assert pairs == [((0, 1), (1, 1)), ((0, 3), (0, 4)), ((1, 1), (1, 2)), ((1, 2), (2, 2)), ((1, 3), (1, 4)),
                     ((2, 0), (2, 1)), ((2, 2), (2, 3)), ((2, 3), (2, 4)), ((3, 1), (3, 2)), ((3, 1), (4, 1)),
                     ((3, 3), (3, 4)), ((4, 3), (4, 4)), ((5, 0), (5, 1)), ((5, 3), (5, 4))]
    assert not load("a_level24.png")[3].walls


def test_portals_link_bottom_of_upper_island_to_top_of_lower():
    s = load("a_portals.png")[3]
    assert s.portals == {(5, 0): (6, 5), (5, 1): (6, 6), (5, 2): (6, 7), (5, 3): (6, 8)}
    assert not load("a_walls.png")[3].portals


def test_white_tile_layers_add_hits():
    # level 9: plain tile 1, yellow tape 2, tape + steel grating 3 (user)
    s = load("a_tiles.png")[3]
    assert [s.hp[3][0], s.hp[3][8], s.hp[7][4]] == [3, 3, 3]
    assert [s.hp[8][c] for c in range(1, 8)] == [2] * 7
    assert s.hp[4][0] == 1 and s.t[4][0] == BLOCK


@pytest.mark.parametrize("name, left", [
    ("a_level23.png", {"ice": 37}), ("a_level24.png", {"jelly": 63}), ("a_timed.png", {"blocks": 31}),
    ("a_walls.png", {"drop": 2}), ("a_tiles.png", {"ice": 22}),
    # three digits fill the badge and cut its outline: "134" used to read as "3"
    ("a_badge3.png", {"ice": 134}),
    # "128": the clipped 8 is not readable; unknown beats the old wrong "2"
    ("a_badge3_cut.png", {}),
    # two NP item cards side by side are drawn smaller: the goal used to be "unknown" (lost level)
    ("items2_53.png", {"drop": 4}), ("items2_72.png", {"drop": 2}),
])
def test_goal_counters(name, left):
    img, cfg, _, _ = load(name)
    assert read_goal(img, cfg).left == left


def test_done_goals_are_dropped():
    # red and blue carry a green tick; yellow 1 and green 3 are still to collect
    img, cfg, _, _ = load("a_goal_done.png")
    g = read_goal(img, cfg)
    assert g.colors == {1, 2} and g.left == {"yellow": 1, "green": 3} and g.done == {"red", "blue"}


def test_side_by_side_portal_islands():
    # the thick island outline and portal glow used to glue all pieces into one blob (no grid)
    img, cfg, g, s = load("portal_islands.png")
    assert (g.rows, g.cols) == (8, 8)
    assert all(row == [True] * 3 + [False] * 2 + [True] * 3 for row in g.present)
    assert [s.t[r][0] for r in range(8)] == [2, 0, 0, 2, 3, 1, 1, 2]
    assert s.portals == {(7, 0): (0, 5), (7, 1): (0, 6), (7, 2): (0, 7)}


def test_checkerboard_of_cones_and_pieces():
    # cones on jelly alternate with green pieces: the nearest green piece is diagonal, the pitch
    # used to come out sqrt(2) too big (7x7 of "specials", no moves)
    from bot.solver import CONE
    img, cfg, g, s = load("a_checker_cones.png")
    assert (g.rows, g.cols) == (9, 9)
    assert all(s.t[r][c] == (CONE if (r + c) % 2 == 0 else 2) for r in range(9) for c in range(9))


def test_green_cages_do_not_shift_the_grid():
    # light-green cage bars used to pull the lattice half a cell down: pieces read as specials/bombs
    from bot.solver import CAGE
    img, cfg, g, s = load("a_green_cages.png")
    assert (g.rows, g.cols) == (9, 11)
    assert [s.t[r][3] for r in range(3)] == [1, 1, 0] and all(s.ov[r][3] & CAGE for r in range(3))
    assert [s.t[3][c] for c in range(3)] == [3, 2, 1]
    assert not any(s.t[r][c] in (5, 13) for r in range(9) for c in range(11))   # no SPECIAL / BOMB


def test_caged_rocket_is_locked():
    # the bot suggested tapping a rocket inside a green cage
    from bot.solver import CAGE, ROCKET_H, find_moves
    img, cfg, g, s = load("a_caged_rocket.png")
    assert s.t[5][4] == ROCKET_H and s.ov[5][4] & CAGE
    assert not any((5, 4) in (m.a, m.b) for m in find_moves(s))


@pytest.mark.parametrize("name, thin, thick", [("a_badge3.png", 0, 64), ("a_ice_cracked.png", 9, 3)])
def test_thick_and_cracked_ice(name, thin, thick):
    # level 45 (user): smooth rim = 2 hits, ragged rim = 1; thin + 2 × thick = the goal badge (15 on the
    # cracked frame; 134 on the first one = 128 + 6 under the three crates)
    from bot.solver import ICE, ICE2
    s = load(name)[3]
    cells = [s.ov[r][c] for r in range(s.R) for c in range(s.C)]
    assert sum(1 for v in cells if v & ICE and not v & ICE2) == thin
    assert sum(1 for v in cells if v & ICE2) == thick


def test_crate_bars_split_pieces_but_not_the_grid():
    # a level full of crates: diagonal bars cut each piece in two blobs, the lattice came out 34 px
    img, cfg, g, s = load("a_crates_split.png")
    assert (g.rows, g.cols) == (9, 7)
    assert [s.ov[1][c] for c in range(7)] == [CAGE, 0, CAGE, CAGE, CAGE, 0, CAGE]


def test_jelly_around_white_tiles_and_under_crates():
    # level 46: the last uncovered cell is the white tile (8, 8); the tile (8, 5) has a thin orange
    # jelly edge, the crate (6, 3) hides its jelly — badge 1 = one uncovered cell
    from bot.solver import reconcile_jelly
    img, cfg, g, s = load("a_jelly_tile.png")
    goal = read_goal(img, cfg)
    reconcile_jelly(s, goal)
    open_ = [(r, c) for r in range(s.R) for c in range(s.C)
             if s.t[r][c] is not None and not s.jelly[r][c] and (r, c) not in s.nojelly]
    assert goal.left == {"jelly": 1} and open_ == [(8, 8)]


def test_inert_grey_boxes_are_holes():
    # level 59 (2026-11-13): dark grey boxes with a red lid and a ✥ sign do nothing (user)
    img, cfg, g, s = load("a_inert_boxes.png")
    assert all(s.t[r][c] is None for r, c in [(0, 5), (4, 0), (4, 5), (4, 10), (8, 5)])
    assert s.t[8][1:5] == [BLOCK] * 4 and s.hp[8][1:5] == [1, 2, 2, 1]


def test_sparse_board_pitch():
    # white tiles almost everywhere: nearest pieces are a knight's move apart, the step looked
    # sqrt(2) too big and the bot swiped a 7x8 phantom grid (2026-11-13)
    img, cfg, grid, s = load("sparse_tiles.png")
    assert (grid.rows, grid.cols) == (9, 11)
    assert s.t[1][5] == BALL


def test_sparse_board_mixed_steps():
    # nearest pieces 1 and sqrt(2) cells apart: the median step (128) fit no lattice, the bot read
    # an 8x9 grid and its tap landed on the ball by chance (level 87, 2026-11-13)
    img, cfg, grid, s = load("sparse_tiles_mixed.png")
    assert (grid.rows, grid.cols) == (9, 11)
    assert s.t[1][5] == BALL


def test_samsung_galaxy_frames():
    from bot.boosters import read_counts
    from bot.digits import read_counter

    img_col, cfg, g_col, s_col = load("s_level_colors.png")
    assert (g_col.rows, g_col.cols) == (8, 8)
    assert abs(g_col.pitch - 119.1) < 2.0
    assert read_goal(img_col, cfg).left == {"red": 13, "ice": 23, "green": 23}
    assert read_counter(img_col, False) == 26
    assert read_counts(img_col) == {"hook": 2, "jab": 2, "uppercut": 2}
    assert best_move(s_col, read_goal(img_col, cfg)) is not None

    img_jel, cfg, g_jel, s_jel = load("s_level_jelly.png")
    assert (g_jel.rows, g_jel.cols) == (9, 9)
    assert abs(g_jel.pitch - 107.5) < 2.0
    assert read_goal(img_jel, cfg).left == {"jelly": 47}
    assert read_counter(img_jel, False) == 21
    assert read_counts(img_jel) == {"hook": 0, "jab": 0, "uppercut": 0}
    assert best_move(s_jel, read_goal(img_jel, cfg)) is not None

