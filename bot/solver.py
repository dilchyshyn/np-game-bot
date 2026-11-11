"""Match-3 simulator and move search for «Грай як чемпіон» on boards of any shape.

Cell content (State.t):
    None     outside the board (hole)          EMPTY    empty board cell
    BLOCK    blocker (stone, ice block)        0..4     coloured piece
    SPECIAL  special piece (rocket etc.)       UNKNOWN  refill from above (colour unknown)
    ITEM     NP-logo item of the `drop` goal: moves and falls like a piece, never matches;
             assumed to be collected when it reaches the lowest cell of its column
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
COLORS = ("red", "yellow", "green", "blue", "purple")

ICE = 1
CAGE = 2
# layers that lock the piece in place (can't swap, doesn't fall)
LOCKING = CAGE
# 2x2 squares count as a match
SQUARES = True

# евристичні оцінки спецфігурок (в одиницях «100 = одна одиниця цілі»)
V_ACTIVATE = 180.0
V_CREATE = {"line4": 90.0, "square": 90.0, "lt": 120.0, "line5": 160.0}
FUTURE = 0.5   # вага наступних ходів: нові фігурки випадкові, тож далекі плани ненадійні


class State:
    __slots__ = ("t", "ov", "hp", "jelly", "iceblocks", "R", "C")

    def __init__(self, t, ov=None, hp=None, jelly=None, iceblocks=()):
        self.R, self.C = len(t), len(t[0])
        self.t = [list(row) for row in t]
        self.ov = [list(row) for row in ov] if ov else [[0] * self.C for _ in range(self.R)]
        self.hp = [list(row) for row in hp] if hp else [[1 if v == BLOCK else 0 for v in row] for row in self.t]
        self.jelly = [list(row) for row in jelly] if jelly else [[False] * self.C for _ in range(self.R)]
        self.iceblocks = set(iceblocks)

    def copy(self) -> "State":
        return State(self.t, self.ov, self.hp, self.jelly, self.iceblocks)

    def key(self):
        return (tuple(map(tuple, self.t)), tuple(map(tuple, self.ov)),
                tuple(map(tuple, self.hp)), tuple(map(tuple, self.jelly)))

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

    def known(self) -> bool:
        return bool(self.colors) or self.ice or self.jelly or self.blocks or self.drop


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
    drop: int = 0                 # items collected at the bottom
    sink: int = 0                 # rows the items moved down

    def value(self, g: Goal) -> float:
        any_goal = g.known()
        v = float(self.cleared)
        v += 100.0 * sum(self.colors[c] for c in g.colors)
        v += (100.0 if g.ice or not any_goal else 15.0) * self.ice
        v += (100.0 if g.jelly or not any_goal else 0.0) * self.jelly
        v += (100.0 if g.blocks else 25.0) * self.hits      # блокери варто бити завжди: відкривають поле
        v += 15.0 * self.cage
        v += self.created + V_ACTIVATE * self.activated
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


def _is_color(v) -> bool:
    return v is not None and 0 <= v <= 4


def find_groups(s: State) -> list[tuple[set[Cell], str]]:
    """Усі збіги на полі: (клітинки, форма) — форма визначає, яка спецфігурка утвориться."""
    t, R, C = s.t, s.R, s.C
    matched: set[Cell] = set()
    line_len: dict[Cell, int] = {}
    in_h: set[Cell] = set()
    in_v: set[Cell] = set()
    for r in range(R):                                   # горизонтальні ряди
        c = 0
        while c < C:
            v, e = t[r][c], c + 1
            if _is_color(v):
                while e < C and t[r][e] == v:
                    e += 1
                if e - c >= 3:
                    for k in range(c, e):
                        matched.add((r, k)); in_h.add((r, k))
                        line_len[(r, k)] = max(line_len.get((r, k), 0), e - c)
            c = e
    for c in range(C):                                   # вертикальні ряди
        r = 0
        while r < R:
            v, e = t[r][c], r + 1
            if _is_color(v):
                while e < R and t[e][c] == v:
                    e += 1
                if e - r >= 3:
                    for k in range(r, e):
                        matched.add((k, c)); in_v.add((k, c))
                        line_len[(k, c)] = max(line_len.get((k, c), 0), e - r)
            r = e
    squares: set[Cell] = set()
    for r in range(R - 1 if SQUARES else 0):             # 2x2 squares
        for c in range(C - 1):
            v = t[r][c]
            if _is_color(v) and t[r][c + 1] == v and t[r + 1][c] == v and t[r + 1][c + 1] == v:
                squares.update(((r, c), (r, c + 1), (r + 1, c), (r + 1, c + 1)))
    matched |= squares

    groups, left = [], set(matched)
    while left:                                          # зв'язні групи одного кольору
        start = left.pop()
        v, grp, stack = t[start[0]][start[1]], {start}, [start]
        while stack:
            r, c = stack.pop()
            for n in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if n in left and t[n[0]][n[1]] == v:
                    left.discard(n); grp.add(n); stack.append(n)
        longest = max((line_len.get(x, 0) for x in grp), default=0)
        if longest >= 5:
            shape = "line5"
        elif grp & in_h and grp & in_v:
            shape = "lt"
        elif longest == 4:
            shape = "line4"
        elif grp & squares:
            shape = "square"
        else:
            shape = "line3"
        groups.append((grp, shape))
    return groups


def gravity(s: State) -> None:
    t, ov = s.t, s.ov
    for c in range(s.C):
        for r in range(s.R - 1, -1, -1):
            if t[r][c] != EMPTY:
                continue
            r2 = r - 1
            while r2 >= 0 and t[r2][c] == EMPTY:
                r2 -= 1
            if r2 < 0 or t[r2][c] is None:
                t[r][c] = UNKNOWN                      # верх сегмента: падає нова фігурка
            elif t[r2][c] == BLOCK or ov[r2][c] & LOCKING:
                continue                               # під блокером лишається порожньо
            else:
                t[r][c], t[r2][c] = t[r2][c], EMPTY


def _hit_blocks(s: State, cells: set[Cell], ev: Events) -> None:
    hit = set()
    for r, c in cells:
        for n in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if s.inside(*n) and s.t[n[0]][n[1]] == BLOCK:
                hit.add(n)
    for r, c in hit:
        s.hp[r][c] -= 1
        ev.hits += 1
        if s.hp[r][c] <= 0:
            s.t[r][c] = EMPTY
            if (r, c) in s.iceblocks:
                s.iceblocks.discard((r, c))
                ev.ice += 1


def resolve(s: State, ev: Events, origin: tuple[Cell, Cell] | None = None) -> None:
    """Знімає всі збіги, застосовує падіння та каскади, накопичує події в ev."""
    first = True
    while True:
        groups = find_groups(s)
        if not groups:
            gravity(s)
            if not find_groups(s):
                return
            continue
        spawn: list[Cell] = []
        for grp, shape in groups:
            if any(s.jelly[r][c] for r, c in grp):
                for r, c in grp:
                    if not s.jelly[r][c]:
                        s.jelly[r][c] = True
                        ev.jelly += 1
            for r, c in grp:
                ev.colors[s.t[r][c]] += 1
                ev.cleared += 1
                if s.ov[r][c] & ICE:
                    ev.ice += 1
                if s.ov[r][c] & CAGE:
                    ev.cage += 1
                s.t[r][c], s.ov[r][c] = EMPTY, 0
            _hit_blocks(s, grp, ev)
            if shape in V_CREATE:
                at = next((x for x in (origin or ()) if x in grp), min(grp)) if first else min(grp)
                spawn.append(at)
                ev.created += V_CREATE[shape]
        for r, c in spawn:
            s.t[r][c] = SPECIAL
        first = False
        gravity(s)


def _items(s: State) -> list[Cell]:
    return [(r, c) for r in range(s.R) for c in range(s.C) if s.t[r][c] == ITEM]


def _collect_items(s: State, ev: Events, depth_before: int) -> None:
    """Removes items that reached the lowest cell of their column; records drop progress."""
    while True:
        done = [(r, c) for r, c in _items(s) if not any(s.t[r2][c] is not None for r2 in range(r + 1, s.R))]
        if not done:
            break
        for r, c in done:
            s.t[r][c] = EMPTY
            ev.drop += 1
            depth_before -= r
        resolve(s, ev)
    ev.sink = max(0, sum(r for r, _ in _items(s)) - depth_before)


def simulate(s: State, a: Cell, b: Cell) -> tuple[State, Events] | None:
    """Результат свайпу a<->b або None, якщо хід неможливий."""
    if not (s.movable(*a) and s.movable(*b)):
        return None
    va, vb = s.t[a[0]][a[1]], s.t[b[0]][b[1]]
    if UNKNOWN in (va, vb) or (va == vb and va != SPECIAL):
        return None
    n, ev = s.copy(), Events()
    depth = sum(r for r, _ in _items(s))
    n.t[a[0]][a[1]], n.t[b[0]][b[1]] = vb, va
    if SPECIAL in (va, vb):
        # ефект спецфігурки залежить від її типу, якого ми ще не розрізняємо:
        # вважаємо, що вона зникає, а її користь оцінюємо константою V_ACTIVATE
        for cell in (a, b):
            if n.t[cell[0]][cell[1]] == SPECIAL:
                n.t[cell[0]][cell[1]] = EMPTY
                ev.activated += 1
        resolve(n, ev, (a, b))
        _collect_items(n, ev, depth)
        return n, ev
    if not any(a in grp or b in grp for grp, _ in find_groups(n)):
        return None
    resolve(n, ev, (a, b))
    _collect_items(n, ev, depth)
    return n, ev


def find_moves(s: State, goal: Goal | None = None) -> list[Move]:
    goal = goal or Goal()
    moves = []
    for r in range(s.R):
        for c in range(s.C):
            if not s.movable(r, c):
                continue
            for b in ((r, c + 1), (r + 1, c)):           # лише вправо/вниз — без дублів
                res = simulate(s, (r, c), b)
                if res:
                    m = Move((r, c), b, res[1], after=res[0])
                    m.value = m.score = res[1].value(goal)
                    moves.append(m)
    return moves


def best_move(s: State, goal: Goal | None = None, depth: int = 2, beam: int = 8,
              exclude: set[tuple[Cell, Cell]] = frozenset()) -> Move | None:
    """Найкращий хід з переглядом на `depth` ходів уперед (променевий пошук шириною `beam`)."""
    goal = goal or Goal()
    moves = [m for m in find_moves(s, goal) if (m.a, m.b) not in exclude]
    if not moves:
        return None
    moves.sort(key=lambda m: m.value, reverse=True)
    if depth > 1:
        for m in moves[:beam]:
            nxt = best_move(m.after, goal, depth - 1, beam)
            if nxt:
                m.score = m.value + FUTURE * nxt.score
    return max(moves, key=lambda m: m.score)
