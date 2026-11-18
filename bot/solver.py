"""Match-3 simulator and move search for «Грай як чемпіон» on boards of any shape.

Cell content (State.t):
    None     outside the board (hole)          EMPTY    empty board cell
    BLOCK    blocker (stone, ice block)        0..4     coloured piece
    SPECIAL  special piece (rocket etc.)       UNKNOWN  refill from above (colour unknown)
    ITEM     NP-logo item of the `drop` goal: moves and falls like a piece, never matches;
             assumed to be collected when it reaches the lowest cell of its column
    CONE     traffic cone: can be swapped like a piece (to line up others), never matches,
             removed by one hit (adjacent match or blast) — per the user
Walls: State.walls — thin bars between two cells: no swap across them (user); whether they
        also cut matches and stop falling is a switch (WALL_BREAKS_MATCH, WALL_BLOCKS_FALL).
Portals: State.portals — exit (bottom cell of a column) -> entry (top cell of another column):
        pieces leaving the exit drop into the entry (two-island levels with red arrow bars).
Layers: State.ov — per-cell ICE / CAGE flags, State.jelly — jelly under the cell,
        State.hp — blocker strength.

Rules (inferred from videos and checked with tools.replay):
  * match = line of 3+ or 2x2 square of one colour;
  * ICE is a floor layer of the cell: the piece on it moves and falls normally, ice stays
    in the cell; a match on that cell breaks it (replay: humans swap iced pieces);
  * CAGE locks the piece: it can't be swapped and doesn't fall, but still matches;
    a match removes the cage with the piece (replay: humans never swap caged pieces);
  * a match hits adjacent blockers by 1;
  * jelly spreads: if any cell of a match has jelly, the whole match gets jelly;
  * pieces fall straight down; refills are UNKNOWN and never assumed to match.
"""
from __future__ import annotations

from dataclasses import dataclass, field

Cell = tuple[int, int]

OUT = None
EMPTY = -2
BLOCK = -1
SPECIAL = 5
UNKNOWN = 6
ITEM = 7
CONE = 8
# walls between cells cut lines of a match / stop pieces falling through them; replay of the
# wall level (6 transitions): both off fits best (0.93/0.96 vs 0.85/0.90 on the moves that differ)
WALL_BREAKS_MATCH = False
WALL_BLOCKS_FALL = False
# cones fall like pieces (False: they stay put like blockers)
CONE_FALLS = True
# special pieces with a recognised type (SPECIAL = type not recognised)
ROCKET_H, ROCKET_V, PROP, BOMB, BALL = 10, 11, 12, 13, 14
ROCKETS = (ROCKET_H, ROCKET_V)
COLORS = ("red", "yellow", "green", "blue", "purple")

ICE = 1
CAGE = 2
# thick ice (always set together with ICE): 2 hits, the first one cracks it (user, level 45: a smooth
# full rim = 2 hits, a thin ragged rim = 1; the goal badge counts hits: 64 thick cells + 3 under crates
# = 134). A crate (green cage) on ice takes the first hit itself (user: crate on thick ice = 3 hits).
ICE2 = 4
# layers that lock the piece in place (can't swap, doesn't fall)
LOCKING = CAGE
# 2x2 squares count as a match
SQUARES = True
# a line of 4 creates a rocket that flies ALONG the line (False: across it). Replay of all recordings:
# horizontal 4 -> vertical rocket 18×, horizontal 0×; vertical 4 -> horizontal rocket 10×, vertical 0×
ROCKET_ALONG = False
# a special activated on a jelly cell spreads jelly over everything it clears
BLAST_JELLY = True
# a blast on a caged piece removes only the cage (False: cage and piece, like a match)
BLAST_KEEPS_CAGED = True
# a propeller clears its cross, then this many parts fly to the cells that help the goal most (user)
PROP_TARGETS = 2
# a propeller going off also hits its 4 neighbours (Royal Match)? No: user 2026-11-13 — only its own cell clears
PROP_CROSS = False

# евристичні оцінки спецфігурок (в одиницях «100 = одна одиниця цілі»)
V_ACTIVATE = 180.0
V_CREATE = {"line4h": 90.0, "line4v": 90.0, "square": 90.0, "lt": 120.0, "line5": 160.0}


def created_kind(shape: str) -> int:
    if shape == "line4h":
        return ROCKET_H if ROCKET_ALONG else ROCKET_V
    if shape == "line4v":
        return ROCKET_V if ROCKET_ALONG else ROCKET_H
    return {"square": PROP, "lt": BOMB, "line5": BALL}[shape]
FUTURE = 0.5   # вага наступних ходів: нові фігурки випадкові, тож далекі плани ненадійні


class State:
    __slots__ = ("t", "ov", "hp", "jelly", "iceblocks", "walls", "portals", "flow", "nojelly", "R", "C")

    def __init__(self, t, ov=None, hp=None, jelly=None, iceblocks=(), walls=frozenset(), portals=None,
                 flow=None, nojelly=frozenset()):
        self.R, self.C = len(t), len(t[0])
        self.t = [list(row) for row in t]
        self.ov = [list(row) for row in ov] if ov else [[0] * self.C for _ in range(self.R)]
        self.hp = [list(row) for row in hp] if hp else [[1 if v == BLOCK else 0 for v in row] for row in self.t]
        self.jelly = [list(row) for row in jelly] if jelly else [[False] * self.C for _ in range(self.R)]
        self.iceblocks = set(iceblocks)
        self.walls = frozenset(walls)          # {frozenset({cell_a, cell_b}), ...}, never changes
        self.portals = portals or {}           # exit cell (bottom of a column) -> entry cell, never changes
        self.flow = flow or None               # cell -> (dr, dc) where its piece falls; None = straight down
        # cells the jelly goal does not count (`reconcile_jelly`): never covered, never spread from
        self.nojelly = frozenset(nojelly)

    def copy(self) -> "State":
        return State(self.t, self.ov, self.hp, self.jelly, self.iceblocks, self.walls, self.portals, self.flow,
                     self.nojelly)

    def key(self):
        return (tuple(map(tuple, self.t)), tuple(map(tuple, self.ov)),
                tuple(map(tuple, self.hp)), tuple(map(tuple, self.jelly)))   # walls are static and their
        # detection may miss a bar on a frame, so they are left out of "did the board change"

    def wall(self, a: Cell, b: Cell) -> bool:
        return bool(self.walls) and frozenset((a, b)) in self.walls

    def inside(self, r: int, c: int) -> bool:
        return 0 <= r < self.R and 0 <= c < self.C

    def movable(self, r: int, c: int) -> bool:
        if not self.inside(r, c):
            return False
        v = self.t[r][c]
        return v is not None and v >= 0 and not self.ov[r][c] & LOCKING


@dataclass
class Goal:
    colors: set[int] = field(default_factory=set)   # які кольори треба збирати
    ice: bool = False
    jelly: bool = False
    blocks: bool = False
    drop: bool = False            # bring the NP-logo item down to the bottom of the board
    left: dict = field(default_factory=dict)   # units still to collect, by goal name (from the badges)
    done: set = field(default_factory=set)     # goals already completed (green tick), by name

    def known(self) -> bool:
        return bool(self.colors) or self.ice or self.jelly or self.blocks or self.drop

    def names(self) -> list[str]:
        """Active goals by name (as in `left`)."""
        return [COLORS[c] for c in sorted(self.colors)] + \
            [n for n in ("ice", "jelly", "blocks", "drop") if getattr(self, n)]

    def counted(self) -> bool:
        """Every active goal has a known remaining count."""
        names = self.names()
        return bool(names) and all(n in self.left for n in names)

    def key(self):
        """Immutable hashable representation of active goals and counts."""
        return (
            tuple(sorted(self.colors)),
            self.ice,
            self.jelly,
            self.blocks,
            self.drop,
            tuple(sorted(self.left.items())),
            tuple(sorted(self.done)),
        )

    def after(self, ev: "Events") -> "Goal":
        """The goal as it stands once `ev` happened: counts reduced, finished goals dropped."""
        g = Goal(set(self.colors), self.ice, self.jelly, self.blocks, self.drop, dict(self.left), set(self.done))
        got = ev.units()
        for name in self.names():
            if name not in g.left:
                continue
            g.left[name] -= got.get(name, 0)
            if g.left[name] <= 0:
                del g.left[name]
                g.done.add(name)
                if name in COLORS:
                    g.colors.discard(COLORS.index(name))
                else:
                    setattr(g, name, False)
        return g


@dataclass
class Events:
    colors: list[int] = field(default_factory=lambda: [0] * 5)
    ice: int = 0
    cage: int = 0
    jelly: int = 0
    hits: int = 0
    cleared: int = 0
    created: float = 0.0
    activated: int = 0
    fly: int = 0                  # unused: propeller targets are simulated (`_prop_fly`)
    bonus: float = 0.0            # rough extra worth of combos that are not simulated cell by cell
    drop: int = 0                 # items collected at the bottom
    sink: int = 0                 # rows the items moved down
    cones: int = 0                # cones removed (also counted in hits)
    broken: int = 0               # blockers destroyed (the `blocks` goal counts these, not hits)
    max_cluster: int = 0          # largest matched colour cluster cleared in the move or cascades
    direct_cluster: int = 0       # largest matched colour cluster on the initial swap wave
    combo_kind: str = ""          # canonical boost-to-boost combo kind (e.g. "BALL+BOMB", "ROCKET+ROCKET")

    def units(self) -> dict:
        """What this move collects, by goal name (uncapped)."""
        d = {COLORS[c]: n for c, n in enumerate(self.colors)}
        d.update(ice=self.ice, jelly=self.jelly, blocks=self.broken, drop=self.drop)
        return d

    def value(self, g: Goal, final: bool = False, weights=None) -> float:
        """`final` — the last move of the level: specials created now can never be used."""
        if weights is not None:
            from .score import evaluate_events
            return evaluate_events(self, g, final=final, weights=weights)
        any_goal = g.known()
        v = float(self.cleared)
        left = g.left

        def cap(name: str, n: int) -> int:
            """Units beyond what the goal still needs (badge number) count for nothing."""
            return min(n, left[name]) if name in left else n

        v += 100.0 * sum(cap(COLORS[c], self.colors[c]) for c in g.colors)
        v += (100.0 if g.ice or not any_goal else 15.0) * (cap("ice", self.ice) if g.ice else self.ice)
        v += (100.0 if g.jelly or not any_goal else 0.0) * (cap("jelly", self.jelly) if g.jelly else self.jelly)
        # blockers are always worth hitting (they open the board); with an ice goal they may hide ice
        # (level 9: iced pieces appear where white tiles broke), so a hit is worth more than half an ice
        if g.blocks:                                   # the counter drops per destroyed blocker
            v += 100.0 * cap("blocks", self.broken) + 40.0 * (self.hits - self.broken - self.cones)
        else:
            v += (60.0 if g.ice else 25.0) * self.hits
        v += 15.0 * self.cage
        v += (0.0 if final else self.created) + V_ACTIVATE * self.activated
        v += (100.0 if any_goal else 30.0) * self.fly + self.bonus
        if g.drop:
            v += 300.0 * self.drop + 40.0 * self.sink
        return v


@dataclass
class Move:
    a: Cell
    b: Cell
    events: Events
    value: float = 0.0        # цінність самого ходу
    score: float = 0.0        # з урахуванням наступних ходів
    after: State | None = None
    wins: bool = False        # completes every goal (only when all remaining counts are known)
    samples: int = 0          # Monte Carlo samples per candidate (`mc_best_move`), 0 = plain search


def _is_color(v) -> bool:
    return v is not None and 0 <= v <= 4


def is_special(v) -> bool:
    return v == SPECIAL or (v is not None and v >= ROCKET_H)


def find_groups(s: State) -> list[tuple[set[Cell], str]]:
    """Усі збіги на полі: (клітинки, форма) — форма визначає, яка спецфігурка утвориться."""
    t, R, C = s.t, s.R, s.C
    matched: set[Cell] = set()
    line_len: dict[Cell, int] = {}
    in_h: set[Cell] = set()
    in_v: set[Cell] = set()
    cut = WALL_BREAKS_MATCH and bool(s.walls)
    for r in range(R):                                   # горизонтальні ряди
        t_r = t[r]
        c = 0
        while c < C:
            v, e = t_r[c], c + 1
            if v is not None and 0 <= v <= 4:
                while e < C and t_r[e] == v and not (cut and s.wall((r, e - 1), (r, e))):
                    e += 1
                if e - c >= 3:
                    ln = e - c
                    for k in range(c, e):
                        rc = (r, k)
                        matched.add(rc)
                        in_h.add(rc)
                        if ln > line_len.get(rc, 0):
                            line_len[rc] = ln
            c = e
    for c in range(C):                                   # вертикальні ряди
        r = 0
        while r < R:
            v, e = t[r][c], r + 1
            if v is not None and 0 <= v <= 4:
                while e < R and t[e][c] == v and not (cut and s.wall((e - 1, c), (e, c))):
                    e += 1
                if e - r >= 3:
                    ln = e - r
                    for k in range(r, e):
                        rc = (k, c)
                        matched.add(rc)
                        in_v.add(rc)
                        if ln > line_len.get(rc, 0):
                            line_len[rc] = ln
            r = e
    squares: set[Cell] = set()
    if SQUARES and R > 1 and C > 1:
        for r in range(R - 1):                           # 2x2 squares
            t_r = t[r]
            t_r1 = t[r + 1]
            for c in range(C - 1):
                v = t_r[c]
                if v is not None and 0 <= v <= 4 and t_r[c + 1] == v and t_r1[c] == v and t_r1[c + 1] == v and not (
                        cut and (s.wall((r, c), (r, c + 1)) or s.wall((r, c), (r + 1, c))
                                 or s.wall((r + 1, c), (r + 1, c + 1)) or s.wall((r, c + 1), (r + 1, c + 1)))):
                    squares.update(((r, c), (r, c + 1), (r + 1, c), (r + 1, c + 1)))
        if squares:
            matched |= squares

    if not matched:
        return []
    groups, left = [], set(matched)
    while left:                                          # зв'язні групи одного кольору
        start = left.pop()
        v, grp, stack = t[start[0]][start[1]], {start}, [start]
        while stack:
            r, c = stack.pop()
            for n in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if n in left and t[n[0]][n[1]] == v and not (cut and s.wall((r, c), n)):
                    left.discard(n); grp.add(n); stack.append(n)
        longest = max((line_len.get(x, 0) for x in grp), default=0)
        if longest >= 5:
            shape = "line5"
        elif grp & in_h and grp & in_v:
            shape = "lt"
        elif longest == 4:
            shape = "line4h" if grp & in_h else "line4v"
        elif grp & squares:
            shape = "square"
        else:
            shape = "line3"
        groups.append((grp, shape))
    return groups


def _has_local_match_at(s: State, r: int, c: int) -> bool:
    """Fast O(1) check whether coloured piece at (r, c) participates in a line of >=3 or a 2x2 square."""
    t = s.t
    v = t[r][c]
    if v is None or not (0 <= v <= 4):
        return False
    R, C = s.R, s.C
    cut = WALL_BREAKS_MATCH and bool(s.walls)
    t_r = t[r]
    # Horizontal check
    c0 = c
    while c0 > 0 and t_r[c0 - 1] == v and not (cut and s.wall((r, c0 - 1), (r, c0))):
        c0 -= 1
    c1 = c + 1
    while c1 < C and t_r[c1] == v and not (cut and s.wall((r, c1 - 1), (r, c1))):
        c1 += 1
    if c1 - c0 >= 3:
        return True
    # Vertical check
    r0 = r
    while r0 > 0 and t[r0 - 1][c] == v and not (cut and s.wall((r0 - 1, c), (r0, c))):
        r0 -= 1
    r1 = r + 1
    while r1 < R and t[r1][c] == v and not (cut and s.wall((r1 - 1, c), (r1, c))):
        r1 += 1
    if r1 - r0 >= 3:
        return True
    # 2x2 square check
    if SQUARES:
        for dr in (-1, 0):
            rr = r + dr
            if 0 <= rr < R - 1:
                row0, row1 = t[rr], t[rr + 1]
                for dc in (-1, 0):
                    cc = c + dc
                    if 0 <= cc < C - 1:
                        if row0[cc] == v and row0[cc + 1] == v and row1[cc] == v and row1[cc + 1] == v:
                            if not (cut and (s.wall((rr, cc), (rr, cc + 1)) or s.wall((rr, cc), (rr + 1, cc))
                                             or s.wall((rr + 1, cc), (rr + 1, cc + 1))
                                             or s.wall((rr, cc + 1), (rr + 1, cc + 1)))):
                                return True
    return False


def _falls(s: State, r: int, c: int) -> bool:
    v = s.t[r][c]
    return v is not None and v != EMPTY and v != BLOCK and not s.ov[r][c] & LOCKING \
        and not (v == CONE and not CONE_FALLS)


# Monte Carlo: when set, a new piece from above gets a colour from this callable instead of UNKNOWN
# (`mc_best_move` only; the plain search keeps refills unknown so nothing is assumed to match).
_REFILL = None


def _flow_maps(s: State):
    """For a flow level: successor of each cell (None = the flow leaves the board there: an exit),
    predecessors (the one in line first), and the cells ordered downstream first. Cached per flow."""
    key = id(s.flow)
    hit = _FLOW_CACHE.get(key)
    if hit and hit[0] is s.flow:
        return hit[1]
    succ, preds = {}, {}
    for (r, c), (dr, dc) in s.flow.items():
        n = (r + dr, c + dc)
        succ[(r, c)] = n if s.inside(*n) and s.t[n[0]][n[1]] is not None and n in s.flow else None
    for cell, n in succ.items():
        if n is not None:
            preds.setdefault(n, []).append(cell)
    for e, ps in preds.items():
        d = s.flow[e]
        ps.sort(key=lambda p: (p[0] + d[0], p[1] + d[1]) != e)   # the predecessor in line first
    dist = {}
    for cell in succ:
        path, x = [], cell
        while x is not None and x not in dist and x not in path:
            path.append(x)
            x = succ[x]
        base = dist.get(x, 0) if x is not None else -1
        if x is not None and x not in dist:                      # a loop: treat as far away
            base = 10 ** 6
        for k, y in enumerate(reversed(path)):
            dist[y] = base + k + 1
    order = sorted(succ, key=lambda x: dist[x])
    res = (succ, preds, order, dist)
    _FLOW_CACHE[key] = (s.flow, res)
    return res


_FLOW_CACHE: dict = {}


def _gravity_flow(s: State, refill=None) -> None:
    """Gravity along a flow field (levels where pieces run sideways, e.g. a snake from the top left
    to an exit at the bottom left; the game shows the direction as a wave of growing cells). An empty
    cell takes the piece of a predecessor (the one in line first); a cell with no predecessor on the
    board is a source and gets a new piece. Cells are visited downstream first, repeated until still."""
    succ, preds, order, _ = _flow_maps(s)
    t = s.t
    ref = refill if refill is not None else _REFILL
    moved = True
    passes = 0
    while moved and passes < 4 * s.R * s.C:          # cap: see gravity()
        passes += 1
        moved = False
        for e in order:
            if t[e[0]][e[1]] != EMPTY:
                continue
            ps = preds.get(e)
            if not ps:
                t[e[0]][e[1]] = UNKNOWN if ref is None else ref()
                moved = True
                continue
            for p in ps:
                if t[p[0]][p[1]] not in (None, EMPTY) and _falls(s, *p):
                    t[e[0]][e[1]], t[p[0]][p[1]] = t[p[0]][p[1]], EMPTY
                    moved = True
                    break


def _progress(s: State, r: int, c: int) -> int:
    """How far an item has come: its row, or on a flow level 1000 minus the steps left to the exit."""
    if s.flow:
        return 1000 - _flow_maps(s)[3].get((r, c), 1000)
    return r


def _item_depth(s: State) -> int:
    return sum(_progress(s, r, c) for r, c in _items(s))


_PORTAL_CACHE: dict = {}


def _portal_feeds(s: State) -> dict[Cell, Cell]:
    """Entry cell -> exit cell, without loops. A closed ring of portals (an exit whose column leads
    back to the entry through other portals, e.g. after a misread pairing) has no refill: a piece
    would circle in it forever and gravity() spun to its cap on every call (likely cause of the live
    hang on 2026-11-12). Such an entry is refilled from above like an ordinary column top."""
    if not s.portals:
        return {}
    feeds = {e: x for x, e in s.portals.items()}

    def top(r: int, c: int) -> Cell:                      # top cell of the segment holding (r, c)
        while r > 0 and s.t[r - 1][c] is not None:
            r -= 1
        return r, c

    for e in list(feeds):
        seen, cur = set(), e
        while cur in feeds and cur not in seen:
            seen.add(cur)
            cur = top(*feeds[cur])
        if cur in seen:                                   # the chain from e runs into a ring
            del feeds[cur]
    return feeds


def gravity(s: State, refill=None) -> None:
    """Pieces fall straight down. The top cell of a segment is refilled with UNKNOWN, unless it is
    a portal entry: then it takes the piece from the portal exit (bottom of another column), which
    in turn is refilled from above. Repeats until nothing moves (portals link columns)."""
    if s.flow:
        _gravity_flow(s, refill=refill)
        return
    t = s.t
    ref = refill if refill is not None else _REFILL
    stop = WALL_BLOCKS_FALL and bool(s.walls)
    feeds = _portal_feeds(s)                              # entry cell -> exit cell
    moved = True
    passes = 0
    # a hard cap: on 2026-11-12 the bot hung for minutes inside this loop on a portal level (state not
    # saved, not reproduced); a board settles in at most R*C passes, anything longer is a cycle
    while moved and passes < 4 * s.R * s.C:
        passes += 1
        moved = False
        for c in range(s.C):
            for r in range(s.R - 1, -1, -1):
                if t[r][c] != EMPTY:
                    continue
                r2 = r - 1
                while r2 >= 0 and t[r2][c] == EMPTY and not (stop and s.wall((r2, c), (r2 + 1, c))):
                    r2 -= 1
                if r2 >= 0 and stop and s.wall((r2, c), (r2 + 1, c)):
                    continue                               # a wall above: nothing falls through it
                if r2 >= 0 and t[r2][c] is not None:
                    if _falls(s, r2, c):
                        t[r][c], t[r2][c] = t[r2][c], EMPTY
                        moved = True
                    continue                               # under a blocker the cell stays empty
                src = feeds.get((r2 + 1, c))               # top of the segment
                if src is None:                            # a new piece drops in from above
                    t[r][c] = UNKNOWN if ref is None else ref()
                    moved = True
                elif _falls(s, *src):
                    t[r][c], t[src[0]][src[1]] = t[src[0]][src[1]], EMPTY
                    moved = True
                # else: the exit is empty or stuck; it may be refilled in this pass and feed us next


def _hit_blocks(s: State, cells: set[Cell], ev: Events) -> None:
    hit = set()
    for r, c in cells:
        for n in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if s.inside(*n) and s.t[n[0]][n[1]] in (BLOCK, CONE):
                hit.add(n)
    for r, c in hit:
        ev.hits += 1
        if s.t[r][c] == CONE:
            s.t[r][c] = EMPTY
            ev.cones += 1
            continue
        s.hp[r][c] -= 1
        if s.hp[r][c] <= 0:
            s.t[r][c] = EMPTY
            ev.broken += 1
            if (r, c) in s.iceblocks:
                s.iceblocks.discard((r, c))
                ev.ice += 1


def reconcile_jelly(s: State, g: "Goal") -> int:
    """More cells look uncovered than the goal badge says are left: some cells don't count. Which
    ones is found by size: the group (or union of groups) of caged cells, 3-hit tiles (steel
    grating) and special pieces whose size equals the surplus exactly. Those cells go to
    `s.nojelly`: never counted, never spreading jelly. Evidence: level 46 (crates: the jelly is
    hidden under them, 2 crates = surplus 2), level 65 2026-11-13 (5 grated tiles = surplus 5;
    the old rule marked caged rockets "covered", their simulated blasts spread phantom jelly and
    the bot chased it for 28 moves, level lost). Without an exact match the old order is kept
    (caged, then specials), still as `nojelly` (cautious: fewer units, no phantom spread).
    Returns how many cells were marked."""
    left = g.left.get("jelly") if g.jelly else None
    if left is None:
        return 0
    open_ = [(r, c) for r in range(s.R) for c in range(s.C)
             if s.t[r][c] is not None and not s.jelly[r][c] and (r, c) not in s.nojelly]
    surplus = len(open_) - left
    if surplus <= 0:
        return 0
    groups = [
        [x for x in open_ if s.ov[x[0]][x[1]] & CAGE],
        [x for x in open_ if s.t[x[0]][x[1]] == BLOCK and s.hp[x[0]][x[1]] >= 3],
        [x for x in open_ if is_special(s.t[x[0]][x[1]]) and not s.ov[x[0]][x[1]] & CAGE],
    ]
    pick = None
    for mask in (1, 2, 4, 3, 5, 6, 7):             # single groups first, specials last
        cells = {x for k, grp in enumerate(groups) if mask >> k & 1 for x in grp}
        if cells and len(cells) == surplus:
            pick = cells
            break
    if pick is None:                               # no exact match: caged, then specials, while needed
        pick = set()
        for grp in (groups[0], groups[2]):
            if len(open_) - len(pick) <= left:
                break
            pick |= set(grp)
    s.nojelly = s.nojelly | frozenset(pick)
    return len(pick)


def part_goal(s: State, g: "Goal") -> tuple["Goal", int]:
    """Jelly levels made of several boards in a row (user, 2026-11-13: the game doesn't show it, but
    the badge then asks for more jelly than this board has open cells). The search then plays for
    this board: its goal is the open cells here, so covering them all scores as a win.
    Returns (goal for this board, estimated number of boards incl. this one; 1 = ordinary level)."""
    left = g.left.get("jelly") if g.jelly else None
    if left is None:
        return g, 1
    open_ = sum(1 for r in range(s.R) for c in range(s.C)
                if s.t[r][c] is not None and s.t[r][c] != OUT and not s.jelly[r][c] and (r, c) not in s.nojelly)
    cells = sum(1 for r in range(s.R) for c in range(s.C)
                if s.t[r][c] is not None and s.t[r][c] != OUT and (r, c) not in s.nojelly)
    if open_ <= 0 or left <= open_:
        return g, 1
    part = Goal(set(g.colors), g.ice, g.jelly, g.blocks, g.drop, dict(g.left), set(g.done))
    part.left["jelly"] = open_
    return part, 1 + -(-(left - open_) // max(cells, 1))


def reconcile_ice(s: State, g: "Goal") -> int:
    """Blockers (white tiles, stone, crates' blocks) hide the ice under them. If the visible ice
    (hits: thick = 2) is less than the goal badge, the rest is under blockers; when there are no
    more blockers than missing units, each of them hides ice (2026-11-12 live loss: badge 3, 2 iced
    cells visible + 1 white tile in the same column; the bot thought an uppercut gives only 2 and
    let the level go). With more blockers than missing units nothing is marked (no false "wins").
    The ice is put on the blocker cell as an ordinary ICE layer: blasts and matches skip a cell's ice
    while the blocker stands, so it needs its own hit afterwards (video of that loss: a propeller
    broke the white tile and the ice under it stayed). Returns how many blockers were marked."""
    left = g.left.get("ice") if g.ice else None
    if not left:
        return 0
    seen = len(s.iceblocks)
    for r in range(s.R):
        for c in range(s.C):
            if s.t[r][c] is not None and s.ov[r][c] & ICE:
                seen += 2 if s.ov[r][c] & ICE2 else 1
    missing = left - seen
    blocks = [(r, c) for r in range(s.R) for c in range(s.C)
              if s.t[r][c] == BLOCK and (r, c) not in s.iceblocks and not s.ov[r][c] & ICE]
    if missing <= 0 or not blocks or len(blocks) > missing:
        return 0
    for r, c in blocks:
        s.ov[r][c] |= ICE
    return len(blocks)


def _crack_ice(s: State, r: int, c: int, ev: "Events") -> None:
    """One hit on the ice of a cell: thick ice cracks (stays as 1-hit ice), thin ice goes. Each hit
    is one unit of the ice goal."""
    ev.ice += 1
    s.ov[r][c] &= ~ICE2 if s.ov[r][c] & ICE2 else ~ICE


def _blast(s: State, cells, ev: Events, jelly: bool, chain: list) -> None:
    """A special's effect on a set of cells (not a match: no damage to neighbours)."""
    for r, c in cells:
        if not s.inside(r, c) or s.t[r][c] is None:
            continue
        v = s.t[r][c]
        # a caged cell gets no jelly from a blast: the blast only breaks the cage, the piece (a
        # special too) stays and the cell stays uncovered (user 2026-11-13)
        if (jelly and BLAST_JELLY and not s.jelly[r][c] and v != BLOCK and (r, c) not in s.nojelly
                and not s.ov[r][c] & CAGE):
            s.jelly[r][c] = True
            ev.jelly += 1
        if s.ov[r][c] & ICE and not s.ov[r][c] & CAGE and v != BLOCK:   # a blocker shields its ice
            _crack_ice(s, r, c, ev)
        if v == CONE:
            s.t[r][c] = EMPTY
            ev.hits += 1
            ev.cones += 1
            continue
        if v == BLOCK:
            s.hp[r][c] -= 1
            ev.hits += 1
            if s.hp[r][c] <= 0:
                s.t[r][c] = EMPTY
                ev.broken += 1
                if (r, c) in s.iceblocks:
                    s.iceblocks.discard((r, c))
                    ev.ice += 1
            continue
        if s.ov[r][c] & CAGE:
            s.ov[r][c] &= ~CAGE
            ev.cage += 1
            if BLAST_KEEPS_CAGED:
                continue
        if _is_color(v) or v == UNKNOWN:
            if v != UNKNOWN:
                ev.colors[v] += 1
            ev.cleared += 1
            s.t[r][c] = EMPTY
        elif is_special(v):
            s.t[r][c] = EMPTY
            chain.append(((r, c), v))


def _area(cell: Cell, k: int) -> list[Cell]:
    return [(cell[0] + dr, cell[1] + dc) for dr in range(-k, k + 1) for dc in range(-k, k + 1)]


def _cross(cell: Cell) -> list[Cell]:
    r, c = cell
    return [(r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)]


def _most_common_colour(s: State) -> int | None:
    n = [0] * 5
    for row in s.t:
        for v in row:
            if _is_color(v):
                n[v] += 1
    return max(range(5), key=n.__getitem__) if any(n) else None


# The goal of the move being simulated: propellers fly to the cells that help it most (user).
# Set by find_moves / glove_options (single-threaded); Goal() = no goal known.
_GOAL: Goal | None = None


def _target_worth(s: State, r: int, c: int, jelly: bool, g: Goal) -> float:
    """How much hitting one cell helps the goal (for a propeller choosing where to fly)."""
    v = s.t[r][c]
    if v is None or v == EMPTY:
        return 0.0
    w = 0.0
    if g.jelly and jelly and BLAST_JELLY and not s.jelly[r][c] and v != BLOCK and (r, c) not in s.nojelly:
        w += 100.0
    if g.ice and (s.ov[r][c] & ICE or (r, c) in s.iceblocks):
        w += 100.0
    if v == BLOCK or v == CONE:
        w += 100.0 if g.blocks and (v == CONE or s.hp[r][c] <= 1) else 40.0 if g.blocks or g.ice else 25.0
    if _is_color(v) and v in g.colors:
        w += 100.0
    if s.ov[r][c] & CAGE:
        w += 15.0
    if is_special(v):
        # the game's propellers fly to plain goal cells, not into specials (2026-11-12, level with
        # jelly, run_20261112_180943 moves 17-18: a special that looked uncovered scored 150 here,
        # the simulated parts set it off and chained, "this move wins" three times in vain; the real
        # parts each covered one plain cell). A goal-useful special ranks just below a plain one;
        # a special stays a fallback target when nothing helps the goal.
        return w - 1.0 if w else 50.0
    return w or (1.0 if _is_color(v) else 0.0)


# tie-break among equally useful propeller targets: 0 = last cell (default), 1 = first, 2 = middle
_PROP_VARIANT = 0


def _prop_fly(s: State, origin: Cell, n: int, ev: Events, jelly: bool, chain: list,
              carry: int | None = None, taken: set | None = None, goal: Goal | None = None,
              prop_variant: int | None = None) -> None:
    """`n` propeller parts each fly to the most useful cell left and hit it (or set off `carry`
    there — a rocket/bomb taken along in a combo)."""
    g = goal or _GOAL or Goal()
    var = _PROP_VARIANT if prop_variant is None else prop_variant
    for _ in range(n):
        cand = [(_target_worth(s, r, c, jelly, g), (r, c)) for r in range(s.R) for c in range(s.C)
                if (r, c) != origin and (taken is None or (r, c) not in taken)]
        top = max((w for w, _ in cand), default=0.0)
        if top <= 0:
            return
        ties = [x for x in cand if x[0] == top]
        best = ties[0 if var == 1 else len(ties) // 2 if var == 2 else -1]
        if taken is not None:
            taken.add(best[1])
        if carry is None:
            _blast(s, [best[1]], ev, jelly, chain)
        else:
            _fire(s, best[1], carry, ev, chain, goal=g, prop_variant=var)


def _jelly_in(s: State, cells) -> bool:
    """Any jelly in a rocket's path or a bomb's square: the whole blast area gets jelly (user)."""
    return any(0 <= i < s.R and 0 <= j < s.C and s.jelly[i][j] for i, j in cells)


_SPEC_SHORT = {ROCKET_H: "ROCKET", ROCKET_V: "ROCKET", PROP: "PROP", BOMB: "BOMB", BALL: "BALL", SPECIAL: "SPECIAL"}
_SPEC_ORDER = {"BALL": 0, "BOMB": 1, "PROP": 2, "ROCKET": 3, "SPECIAL": 4}


def _combo_label(k1: int, k2: int) -> str:
    n1 = _SPEC_SHORT.get(k1, "SPECIAL")
    n2 = _SPEC_SHORT.get(k2, "SPECIAL")
    pair = sorted((n1, n2), key=lambda x: _SPEC_ORDER.get(x, 9))
    if pair == ["BOMB", "ROCKET"]:
        return "ROCKET+BOMB"
    if pair == ["BOMB", "PROP"]:
        return "PROP+BOMB"
    if pair == ["PROP", "ROCKET"]:
        return "PROP+ROCKET"
    return f"{pair[0]}+{pair[1]}"


def _fire(s: State, cell: Cell, kind: int, ev: Events, chain: list, colour: int | None = None,
          goal: Goal | None = None, prop_variant: int | None = None) -> None:
    """One special going off at `cell` (already removed from the board)."""
    r, c = cell
    jelly = s.jelly[r][c]
    if kind in ROCKETS:
        # user 2026-11-13: a rocket off jelly still covers its whole path when any cell on the path
        # has jelly
        path = [(r, k) for k in range(s.C)] if kind == ROCKET_H else [(k, c) for k in range(s.R)]
        _blast(s, path, ev, jelly or _jelly_in(s, path), chain)
    elif kind == BOMB:                                 # same for a bomb's 3x3 (user 2026-11-13)
        area = _area(cell, 1)
        _blast(s, area, ev, jelly or _jelly_in(s, area), chain)
    elif kind == PROP:
        _blast(s, [cell] + (_cross(cell) if PROP_CROSS else []), ev, jelly, chain)
        _prop_fly(s, cell, PROP_TARGETS, ev, jelly, chain, goal=goal, prop_variant=prop_variant)
    elif kind == BALL:
        colour = _most_common_colour(s) if colour is None else colour
        # a ball on jelly spreads it over the colour it clears: level 87 (2026-11-13) a ball tap on
        # the only jelly cell gave +13 (91 -> 78). Level 65 earlier looked the other way (badge stayed
        # 73) — possibly the ball was not on jelly there
        _blast(s, [(i, j) for i in range(s.R) for j in range(s.C) if s.t[i][j] == colour], ev, jelly or BALL_JELLY, chain)
    else:
        ev.activated += 1                              # type not recognised: constant worth


def _combo(s: State, cell: Cell, k1: int, k2: int, ev: Events, chain: list,
           goal: Goal | None = None, prop_variant: int | None = None) -> None:
    """Two specials swapped onto each other at `cell` (user + Royal Match rules; propeller and
    ball combos are approximated: their carried effect lands on cells the game picks)."""
    r, c = cell
    jelly = s.jelly[r][c]
    kinds = {k1, k2}
    ev.combo_kind = _combo_label(k1, k2)
    if SPECIAL in kinds:
        ev.activated += 2
    elif k1 == BALL and k2 == BALL:
        # the whole board is cleared (video 2026-11-12, npgame_bot_20261112_020213 102.5 s), but
        # jelly reached only 13 of 27 cells (all of one colour + some others; rule unknown).
        # Cautious (user): jelly spreads to the most common colour only, the rest without it
        colour = _most_common_colour(s)
        cells = [(i, j) for i in range(s.R) for j in range(s.C)]
        _blast(s, [x for x in cells if s.t[x[0]][x[1]] == colour], ev, jelly or BALL_JELLY, chain)
        _blast(s, cells, ev, False, chain)
    elif BALL in kinds:
        # user 2026-11-13: ball + rocket spawns many rockets that all fire — every piece of one colour
        # becomes the other special and goes off; rockets keep the direction of the swapped one (user)
        other = k2 if k1 == BALL else k1
        colour = _most_common_colour(s)
        cells = [(i, j) for i in range(s.R) for j in range(s.C) if s.t[i][j] == colour]
        _blast(s, cells, ev, jelly or BALL_JELLY, chain)
        ev.bonus += 60.0 * len(cells)
        taken = set()          # user: one propeller per target cell (a 2-hit tile gets only one)
        for x in cells:
            kind = other                               # user: a vertical rocket spawns vertical ones
            if kind == PROP:
                _prop_fly(s, x, 1, ev, jelly, chain, taken=taken, goal=goal, prop_variant=prop_variant)
            else:
                _fire(s, x, kind, ev, chain, goal=goal, prop_variant=prop_variant)
    elif k1 == PROP and k2 == PROP:
        _blast(s, [cell] + (_cross(cell) if PROP_CROSS else []), ev, jelly, chain)
        _prop_fly(s, cell, 2 * PROP_TARGETS, ev, jelly, chain, goal=goal, prop_variant=prop_variant)
    elif PROP in kinds:                                # the propeller carries the other special
        # user 2026-11-13: bomb + propeller gives "2 bombs and a propeller" — the propeller splits
        # as usual and each part carries the special (was: one carried special)
        _blast(s, [cell] + (_cross(cell) if PROP_CROSS else []), ev, jelly, chain)
        _prop_fly(s, cell, PROP_TARGETS, ev, jelly, chain, carry=k1 if k2 == PROP else k2, goal=goal,
                  prop_variant=prop_variant)
    elif k1 == BOMB and k2 == BOMB:                    # 7x7 (bot recording 2026-11-12, user)
        area = _area(cell, 3)
        _blast(s, area, ev, jelly or _jelly_in(s, area), chain)
    elif BOMB in kinds:                                # rocket + bomb: three rows and three columns
        area = [(i, j) for i in range(s.R) for j in range(s.C) if abs(i - r) <= 1 or abs(j - c) <= 1]
        _blast(s, area, ev, jelly or _jelly_in(s, area), chain)
    else:                                              # rocket + rocket: row and column
        area = [(r, k) for k in range(s.C)] + [(k, c) for k in range(s.R)]
        _blast(s, area, ev, jelly or _jelly_in(s, area), chain)


def _run_chain(s: State, ev: Events, chain: list, goal: Goal | None = None,
               prop_variant: int | None = None) -> None:
    while chain:
        cell, kind = chain.pop()
        _fire(s, cell, kind, ev, chain, goal=goal, prop_variant=prop_variant)


def resolve(s: State, ev: Events, origin: tuple[Cell, Cell] | None = None, refill=None) -> None:
    """Знімає всі збіги, застосовує падіння та каскади, накопичує події в ev."""
    first = True
    for _ in range(60):                     # cap on cascade rounds (see gravity(): one hang, cause unknown)
        groups = find_groups(s)
        if not groups:
            gravity(s, refill=refill)
            if not find_groups(s):
                return
            continue
        spawn: list[tuple[Cell, int]] = []
        for grp, shape in groups:
            glen = len(grp)
            if glen > ev.max_cluster:
                ev.max_cluster = glen
            if first and glen > ev.direct_cluster:
                ev.direct_cluster = glen
            if any(s.jelly[r][c] for r, c in grp):
                for r, c in grp:
                    if not s.jelly[r][c] and (r, c) not in s.nojelly:
                        s.jelly[r][c] = True
                        ev.jelly += 1
            for r, c in grp:
                ev.colors[s.t[r][c]] += 1
                ev.cleared += 1
                ov = s.ov[r][c]
                if ov & CAGE:                        # the crate takes the hit, ice under it stays
                    ev.cage += 1
                    s.ov[r][c] = ov & ~CAGE
                elif ov & ICE:
                    _crack_ice(s, r, c, ev)
                s.t[r][c] = EMPTY
            _hit_blocks(s, grp, ev)
            if shape in V_CREATE:
                at = next((x for x in (origin or ()) if x in grp), min(grp)) if first else min(grp)
                spawn.append((at, created_kind(shape)))
                ev.created += V_CREATE[shape]
        for (r, c), kind in spawn:
            s.t[r][c] = kind
        first = False
        gravity(s, refill=refill)


def _items(s: State) -> list[Cell]:
    t = s.t
    return [(r, c) for r in range(s.R) if ITEM in t[r] for c in range(s.C) if t[r][c] == ITEM]


def _has_items(s: State) -> bool:
    return any(ITEM in row for row in s.t)


def _collect_items(s: State, ev: Events, depth_before: int, refill=None) -> None:
    """Removes items that reached the lowest cell of their column; records drop progress."""
    while True:
        items = _items(s)
        if not items:
            break
        if s.flow:
            succ = _flow_maps(s)[0]
            done = [x for x in items if x in succ and succ[x] is None]
        else:
            done = [(r, c) for r, c in items if (r, c) not in s.portals
                    and not any(s.t[r2][c] is not None for r2 in range(r + 1, s.R))]
        if not done:
            break
        for r, c in done:
            s.t[r][c] = EMPTY
            ev.drop += 1
            depth_before -= _progress(s, r, c)
        resolve(s, ev, refill=refill)
    ev.sink = max(0, _item_depth(s) - depth_before)


def simulate(s: State, a: Cell, b: Cell, goal: Goal | None = None,
             refill=None, prop_variant: int | None = None) -> tuple[State, Events] | None:
    """Result of swiping a<->b, or of tapping a special when a == b; None if the move is impossible."""
    if not (s.movable(*a) and s.movable(*b)):
        return None
    va, vb = s.t[a[0]][a[1]], s.t[b[0]][b[1]]
    if s.wall(a, b):
        return None
    if a == b:
        if not is_special(va):
            return None
    elif UNKNOWN in (va, vb) or (va == vb and not is_special(va)):
        return None
    elif (ITEM in (va, vb) or CONE in (va, vb)) and (is_special(va) or is_special(vb)):
        # user (2026-11-12): a special can't be swapped with the NP item; nor with a cone: live, a
        # ball↔cone swap was ignored twice (no animation, move counter kept) and the bot stopped
        return None

    sa, sb = is_special(va), is_special(vb)
    if not sa and not sb:
        # Fast O(1) local match check before allocating State.copy() or scanning the whole board
        s.t[a[0]][a[1]], s.t[b[0]][b[1]] = vb, va
        matched = _has_local_match_at(s, a[0], a[1]) or _has_local_match_at(s, b[0], b[1])
        s.t[a[0]][a[1]], s.t[b[0]][b[1]] = va, vb
        if not matched:
            return None

    n, ev = s.copy(), Events()
    has_it = _has_items(s)
    depth = _item_depth(s) if has_it else 0
    n.t[a[0]][a[1]], n.t[b[0]][b[1]] = vb, va
    chain: list = []
    if a == b:
        n.t[a[0]][a[1]] = EMPTY
        _fire(n, a, va, ev, chain, goal=goal, prop_variant=prop_variant)
    elif sa and sb:
        n.t[a[0]][a[1]] = n.t[b[0]][b[1]] = EMPTY
        _combo(n, b, va, vb, ev, chain, goal=goal, prop_variant=prop_variant)
    elif sa or sb:
        # the special moves to the other cell and goes off there; a ball takes the colour it met
        at, kind, other = (b, va, vb) if sa else (a, vb, va)
        n.t[at[0]][at[1]] = EMPTY
        _fire(n, at, kind, ev, chain, other if _is_color(other) else None, goal=goal,
              prop_variant=prop_variant)
    _run_chain(n, ev, chain, goal=goal, prop_variant=prop_variant)
    resolve(n, ev, (a, b), refill=refill)
    if has_it:
        _collect_items(n, ev, depth, refill=refill)
    return n, ev


def find_moves(s: State, goal: Goal | None = None, final: bool = False,
               weights=None) -> list[Move]:
    global _GOAL
    goal = goal or Goal()
    _GOAL = goal
    moves = []
    for r in range(s.R):
        for c in range(s.C):
            if not s.movable(r, c):
                continue
            for b in ((r, c + 1), (r + 1, c), (r, c)):   # right/down only (no duplicates) + tap
                res = simulate(s, (r, c), b, goal=goal)
                if res:
                    m = Move((r, c), b, res[1], after=res[0])
                    m.value = m.score = res[1].value(goal, final, weights=weights)
                    moves.append(m)
    return moves


def _wins_whatever_targets(s: State, m: "Move", goal: Goal) -> bool:
    """A move is claimed to finish the level only if it does so whichever of the equally useful
    cells the propeller parts fly to (all logs up to 2026-11-12: about 15 "this move wins" claims
    were wrong, nearly all with specials; run_20261112_180943 moves 18-19: the real parts covered
    other cells than the simulated ones and the simulated cascade never happened)."""
    for v in (1, 2):
        res = simulate(s, m.a, m.b, goal=goal, prop_variant=v)
        if res is None or goal.after(res[1]).known():
            return False
    return True


V_WIN = 1000.0     # a move that completes every goal (all counts known) beats any set-up


def best_move(s: State, goal: Goal | None = None, depth: int = 2, beam: int = 8,
              exclude: set[tuple[Cell, Cell]] = frozenset(), moves_left: int | None = None,
              weights=None, use_tt: bool = True, parallel_workers: int = 1) -> Move | None:
    moves = ranked_moves(s, goal, depth, beam, exclude, moves_left, weights=weights,
                         use_tt=use_tt, parallel_workers=parallel_workers)
    return max(moves, key=lambda m: m.score) if moves else None


def ranked_moves(s: State, goal: Goal | None = None, depth: int = 2, beam: int = 8,
                 exclude: set[tuple[Cell, Cell]] = frozenset(), moves_left: int | None = None,
                 weights=None, use_tt: bool = True, parallel_workers: int = 1) -> list[Move]:
    """Best move looking `depth` moves ahead (beam search of width `beam`).

    `moves_left` (from the counter) bounds the look-ahead: plans beyond the last move are worthless,
    and on the last move a freshly created special is worth nothing. Deeper levels see the goal as
    it stands after the earlier moves (`Goal.after`), so units beyond the badge count are not
    counted twice; a move that finishes the level gets `V_WIN` and is not searched further."""
    from .search import GLOBAL_TT, search_ranked_moves
    return search_ranked_moves(
        s, goal, depth, beam, exclude, moves_left,
        weights=weights, tt=GLOBAL_TT if use_tt else None, parallel_workers=parallel_workers
    )


# jelly endgame (user 2026-11-13, level 86 lost with 4 hard-to-reach cells and 12 idle moves): when
# few uncovered cells are left, a special that can later cover them is worth part of a jelly unit
# per cell — propeller (flies anywhere), rocket whose line holds them, bomb next to them, ball
JELLY_ENDGAME_CELLS = 8
V_POTENTIAL = 60.0
# a ball spreads jelly over the colour it clears in any case, on jelly or not (user 2026-11-13;
# level 87: a ball tap gave +13). Level 65 looked the other way once — recheck if it misleads
BALL_JELLY = True
V_POTENTIAL_EARLY = 30.0


def jelly_potential(s: State, g: Goal) -> float:
    """Uncovered goal cells the specials now on the board could cover later (jelly goal only),
    summed over the specials and capped at the uncovered count. Lets the search build specials
    that will pay off after its horizon (user 2026-11-13: "let it see how to build specials and
    cover jelly"). Rocket: its line, if the line has jelly or it stands on jelly; bomb: its 3x3,
    same condition; propeller on jelly: 2 cells; ball on jelly: the uncovered cells of its best
    colour (it spreads jelly over the colour it clears, level 87: a ball tap gave +13)."""
    if not g.jelly:
        return 0.0
    open_ = {(r, c) for r in range(s.R) for c in range(s.C)
             if s.t[r][c] is not None and s.t[r][c] != BLOCK and not s.jelly[r][c] and (r, c) not in s.nojelly}
    if not open_:
        return 0.0
    by_colour: dict[int, int] = {}
    for r, c in open_:
        if _is_color(s.t[r][c]):
            by_colour[s.t[r][c]] = by_colour.get(s.t[r][c], 0) + 1
    total = 0
    for r in range(s.R):
        for c in range(s.C):
            v = s.t[r][c]
            if v is None or not is_special(v) or s.ov[r][c] & CAGE:
                continue
            if v == PROP:
                n = min(len(open_), PROP_TARGETS) if s.jelly[r][c] else 0
            elif v == BALL:
                n = max(by_colour.values(), default=0) if (s.jelly[r][c] or BALL_JELLY) else 0
            else:
                area = ([(r, k) for k in range(s.C)] if v == ROCKET_H else
                        [(k, c) for k in range(s.R)] if v == ROCKET_V else
                        _area((r, c), 1) if v == BOMB else [])
                n = len(open_.intersection(area)) if (s.jelly[r][c] or _jelly_in(s, area)) else 0
            total += n
    return float(min(total, len(open_)))


def potential_weight(s: State) -> float:
    """Worth of one coverable cell: more in the endgame, when nothing else reaches the last cells."""
    open_n = sum(1 for r in range(s.R) for c in range(s.C)
                 if s.t[r][c] is not None and s.t[r][c] != BLOCK and not s.jelly[r][c] and (r, c) not in s.nojelly)
    return V_POTENTIAL if open_n <= JELLY_ENDGAME_CELLS else V_POTENTIAL_EARLY


def _colours_on(s: State) -> list[int]:
    cols = sorted({v for row in s.t for v in row if _is_color(v)})
    return cols or list(range(5))


def mc_best_move(s: State, goal: Goal | None = None, depth: int = 2, beam: int = 8,
                 exclude: set[tuple[Cell, Cell]] = frozenset(), moves_left: int | None = None,
                 budget: float = 1.5, top: int = 6, seed: int | None = None, mode: str = "luck") -> Move | None:
    """Like `best_move`, but the `top` best candidates of the plain search are re-scored by Monte
    Carlo: new pieces from above get random colours (uniform over the colours on the board), so
    lucky cascades and what the next move can do on the refilled board are counted on average.
    Samples go round-robin over the candidates until `budget` seconds are spent; each sample is the
    move's own value plus FUTURE x the best next move (plain one-move search) on the sampled board.
    A move that wins for sure (all counts known) is returned at once.

    mode "full": each sample = move value + FUTURE x best next move on the sampled board (replaces the
    plain score, so the look-ahead shrinks to two moves). mode "luck": the plain depth-`depth` score
    is kept and only the expected extra worth of the move itself (lucky cascades, a chance to win
    now) is added: score = plain score + mean(sampled value) - value with unknown refills."""
    import random
    import time
    global _REFILL
    goal = goal or Goal()
    deadline = time.monotonic() + budget
    moves = ranked_moves(s, goal, depth, beam, exclude, moves_left)
    if not moves:
        return None
    moves.sort(key=lambda m: m.score, reverse=True)
    if moves[0].wins or budget <= 0 or len(moves) == 1:
        return moves[0]
    cands = moves[:top]
    rng = random.Random(seed)
    cols = _colours_on(s)
    final = moves_left == 1
    counted = goal.counted()
    ahead = mode == "full" and depth > 1 and (moves_left is None or moves_left > 1)
    sums = [0.0] * len(cands)
    n = 0
    try:
        while time.monotonic() < deadline or n < 2:
            for i, m in enumerate(cands):
                _REFILL = lambda: rng.choice(cols)
                res = simulate(s, m.a, m.b)
                _REFILL = None
                if res is None:
                    continue
                after, ev = res
                v = ev.value(goal, final)
                g2 = goal.after(ev)
                if counted and not g2.known():
                    v += V_WIN
                elif ahead:
                    nxt = best_move(after, g2, 1, beam, moves_left=None if moves_left is None else moves_left - 1)
                    if nxt:
                        v += FUTURE * nxt.score
                sums[i] += v
            n += 1
    finally:
        _REFILL = None
    for m, total in zip(cands, sums):
        m.score = total / n if mode == "full" else m.score + total / n - m.value
    best = max(cands, key=lambda m: m.score)
    best.samples = n
    return best


def goal_units(ev: Events, g: Goal) -> int:
    """Goal units this move achieves (capped by what is still needed)."""
    got = ev.units()
    return sum(min(got[n], g.left[n]) if n in g.left else got[n] for n in g.names())


def untyped_special_moves(s: State) -> set[tuple[Cell, Cell]]:
    """Moves that touch a special of unrecognised type (`SPECIAL`). Such a cell may be a misread
    ordinary object, and a wrong swap costs a move, so the live bot excludes them by default."""
    out = set()
    for r in range(s.R):
        for c in range(s.C):
            for b in ((r, c + 1), (r + 1, c), (r, c)):
                if s.inside(*b) and SPECIAL in (s.t[r][c], s.t[b[0]][b[1]]):
                    out.add(((r, c), b))
    return out


# glove boosters (see bot/boosters.py): hook = row, jab = one cell, uppercut = column
GLOVE_CELLS = {
    "hook": lambda s, r, c: [(r, k) for k in range(s.C)],
    "jab": lambda s, r, c: [(r, c)],
    "uppercut": lambda s, r, c: [(k, c) for k in range(s.R)],
}


def apply_glove(s: State, glove: str, cell: Cell, goal: Goal | None = None,
                refill=None) -> tuple[State, Events]:
    """A glove hit on `cell`: like a special's blast (no move spent). Jelly spreads over the cleared
    cells only if the tapped cell has jelly (user, same as for specials)."""
    n, ev = s.copy(), Events()
    has_it = _has_items(s)
    depth = _item_depth(s) if has_it else {}
    chain: list = []
    _blast(n, GLOVE_CELLS[glove](n, *cell), ev, n.jelly[cell[0]][cell[1]], chain)
    _run_chain(n, ev, chain, goal=goal)
    resolve(n, ev, refill=refill)
    if has_it:
        _collect_items(n, ev, depth)
    return n, ev


def glove_options(s: State, goal: Goal, counts: dict) -> list[tuple[str, Cell, State, Events]]:
    """Every distinct glove use available (one per row for the hook, per column for the uppercut,
    unless jelly makes the tapped cell matter)."""
    global _GOAL
    _GOAL = goal
    out = []
    for glove, fn in GLOVE_CELLS.items():
        if not counts.get(glove):
            continue
        seen = set()
        for r in range(s.R):
            for c in range(s.C):
                if s.t[r][c] is None or s.t[r][c] == EMPTY:
                    continue
                cells = fn(s, r, c)
                key = (r, c) if glove == "jab" else (tuple(cells), s.jelly[r][c])
                if key in seen:
                    continue
                seen.add(key)
                after, ev = apply_glove(s, glove, (r, c))
                out.append((glove, (r, c), after, ev))
    return out


def best_glove(s: State, goal: Goal, counts: dict) -> tuple[str, Cell, State, Events] | None:
    """Most goal units from one glove use, over the gloves with a positive count."""
    opts = glove_options(s, goal, counts)
    if not opts:
        return None
    best = max(opts, key=lambda o: (goal_units(o[3], goal), o[3].value(goal)))
    return None if goal_units(best[3], goal) == 0 else best


def win_line(s: State, goal: Goal, moves_left: int, beam: int = 6) -> bool:
    """Can `moves_left` moves complete every goal, as far as the simulator can tell? Refills are
    UNKNOWN, so a line that needs lucky new pieces is not found (errs on the side of "no")."""
    if not goal.counted():
        return False
    if not goal.known():
        return True
    if moves_left <= 0:
        return False
    moves = find_moves(s, goal, final=moves_left == 1)
    for m in moves:
        if not goal.after(m.events).known():
            return True
    if moves_left == 1:
        return False
    moves.sort(key=lambda m: m.value, reverse=True)
    return any(win_line(m.after, goal.after(m.events), moves_left - 1, beam) for m in moves[:beam])


def glove_plan(s: State, goal: Goal, counts: dict, moves_left: int = 1, width: int = 6,
               beam: int = 6, max_gloves: int = 0) -> list[tuple[str, Cell]] | None:
    """Gloves to use now so that the remaining `moves_left` moves win the level: [] if they win
    without gloves, None if no glove sequence the search finds wins (then keep the gloves — they are
    per account, never spend one on a level that stays lost).

    Beam search over glove sequences: a glove may score goal units itself or set up a move — clear
    a blocker so a rocket falls next to a bomb, open a line for a ball. Each step keeps the `width`
    best positions, ranked by goal units of the glove plus the value of the best move after it."""
    if not goal.counted():
        return None
    if win_line(s, goal, moves_left, beam):
        return []
    limit = max_gloves or sum(n for n in counts.values() if n)
    frontier = [(s, goal, dict(counts), [])]
    for _ in range(limit):
        ranked = []
        for st, g, cnt, plan in frontier:
            for glove, cell, after, ev in glove_options(st, g, cnt):
                g2 = g.after(ev)
                step = plan + [(glove, cell)]
                if not g2.known():
                    return step
                cnt2 = dict(cnt)
                cnt2[glove] -= 1
                moves = find_moves(after, g2, final=moves_left == 1)
                if any(not g2.after(m.events).known() for m in moves):
                    return step                            # glove(s) + one move win
                h = 1000.0 * goal_units(ev, g) + max((m.value for m in moves), default=0.0)
                ranked.append((h, after, g2, cnt2, step))
        if not ranked:
            return None
        ranked.sort(key=lambda x: x[0], reverse=True)
        frontier = [x[1:] for x in ranked[:width]]
        if moves_left > 1:
            for after, g2, _, step in frontier:
                if win_line(after, g2, moves_left, beam):
                    return step
    return None
