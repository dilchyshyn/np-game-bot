# CLAUDE.md

Bot for the Match-3 promo game «Грай як чемпіон» (inside the Nova Poshta app). Reads an Android phone screen over ADB, recognises an arbitrarily shaped board, picks a move by simulation, swipes.

## Language

- Talk to the user in **Ukrainian**.
- Write CLAUDE.md, memory files, plans and new code comments/docstrings in **English** (saves tokens; user's request). Existing Ukrainian comments may stay until a file is touched anyway.
- User-facing CLI output and commit messages stay **Ukrainian**.

## Hard constraint

Game attempts and per-level moves are limited. **Never run live swipes to test something.** Calibrate offline on frames (`tests/data/`, `samples/`, `tools.replay`); on the phone use `--dry-run` first. Live runs only with `--max-moves N` and the user's explicit go-ahead.

## Git

- One commit per feature/fix, right after tests pass, then `git push`. Remote: `dilchyshyn/np-game-bot` (private).
- Never pipe pytest into `tail` in a commit chain — it swallows the exit code (this already caused a commit with a failing test). Use `pytest -q && git commit ...`.
- Not committed: `samples/`, `debug/`, `config.toml`. Reference frames for tests live in `tests/data/`.

## Commands

```bash
.venv/bin/python -m pytest -q                          # all tests
.venv/bin/python -m pyflakes bot tools tests           # lint
.venv/bin/python -m tools.overlay samples/**/*.png     # recognition + chosen move drawn → debug/
.venv/bin/python -m tools.replay samples/youtube/*.mp4 # simulator vs. real recorded moves
.venv/bin/python -m tools.capture                      # record frames while a human plays
.venv/bin/python -m bot.main --dry-run                 # hints only, no swipes (debug/latest.png)
.venv/bin/python -m bot.main --max-moves 3             # live moves
```

Environment: Fedora/Wayland, Python 3.15 in `.venv`. No 3.15 wheels for `pyyaml` → config is `tomllib` (`config.toml`, optional). No `mss`/PyAutoGUI (Wayland) — ADB only. OpenCV cannot decode AV1: read video via `ffmpeg` (see `tools/replay.frames_from`), not `cv2.VideoCapture`.

## Pipeline

`device.wait_stable` → `grid.detect_grid` → `classify.classify_cells` → `goal.read_goal` → `solver.best_move` → `device.swipe`

- `bot/device.py` — ADB screencap/swipe. Stability = few changed pixels inside `board_roi` **and** identical recognised state on two consecutive frames (ice glints add pixel noise; cascade tails change state).
- `bot/grid.py` — lattice pitch/phase from saturated piece blobs (jelly hue 6–17 masked out — it glues blobs), then every lattice node in `board_roi` tested for "not background". Pitch differs per level; boards can be several islands — don't filter nodes by connectivity.
- `bot/classify.py` — hue features: cell centre = content, cell rim = layers (ice, cage, jelly). Hue bands documented at top of file.
- `bot/goal.py` — goal from icons in the «Цілі» panel by hue (no OCR): colours, `ice`, `jelly`.
- `bot/solver.py` — `State` (`t` content, `ov` layers, `hp` blocker strength, `jelly`), `simulate`/`resolve`/`gravity`, beam search `best_move(depth, beam)`, scoring `Events.value(goal)`.
- `bot/main.py` — loop; if the state is unchanged after a swipe the move goes into `rejected`; stops after 5 rejections.
- `tools/replay.py` — finds the human move between stable states, compares simulated vs. real board on known cells, lists top mismatches.

## Simulator rules

Inferred from videos, not documentation — if `tools.replay` on recordings disagrees, fix `solver.py`:

- match = line of 3+ or 2×2 square (`SQUARES`; replay on all 6 videos: 72/105 explained with squares vs 69/105 without — weak evidence, recheck on user's recordings); line 4 / square / L-T / line 5 create a special piece;
- ice is a **floor layer** of the cell: the piece on it swaps and falls normally, the ice stays; a match on the cell breaks it (replay: humans swap iced pieces — 43/56 explained vs 36/56 with ice locking);
- cage **locks** the piece (no swap, no falling), still matches; a match removes it with the piece (15/29 vs 5/29 without locking);
- jelly **spreads**: if any cell of a match has jelly, the whole match gets jelly (goal = cover N cells);
- a match hits adjacent blockers by 1 (stone 1 hp, striped block/crate 2 hp, ice block 1 hp and counts as ice);
- falling is vertical only, never through holes; refills from the top are `UNKNOWN` and match nothing.

Known simplifications: special piece type not distinguished (activation scored by constant `V_ACTIVATE`), boosters unused, goal counters and remaining moves not read.

Replay baseline (ice levels 1, 3, 5, 9): 43/56 transitions explained, 97.6% cell agreement on them. Remaining unexplained ones are mostly special-piece activations (effects not modelled) and cascades from unknown refills. Video-based tuning is only a rough check (user's view too): real calibration happens on the user's own recordings. To test a rule hypothesis, flip it in `solver.py` and compare replay numbers before/after.

## Calibration

Thresholds and screen regions (`board_roi`, `goal_roi`, as screen fractions) were tuned on iPhone videos 888×1920 (`samples/youtube/`, channel SLAVIC_THUNDER). For the user's Android phone: record with `tools.capture`, check with `tools.overlay` / `tools.replay`, change `config.toml` or hue bands in `classify.py`. After any recognition change run `tests/test_vision.py` (reference boards for levels 1, 5, 9, 12, 17).

## Roadmap

Full remaining plan: `~/.claude/plans/pasted-content-id-728d-snuggly-falcon.md` (phone setup → replay-driven rule fixes → digit reading, special types, Monte Carlo refills, offline benchmark → screen flow, boosters → live tests).
