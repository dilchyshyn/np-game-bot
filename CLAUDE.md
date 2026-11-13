# CLAUDE.md

Bot for the Match-3 promo game «Грай як чемпіон» (inside the Nova Poshta app). Reads an Android phone screen over ADB, recognises an arbitrarily shaped board, picks a move by simulation, swipes.

## Status (2026-11-12, end of session 6)

- Phone: Xiaomi `2311DRK48G`, 1220×2712, Android 16. `bot.device.screenshot` = raw `screencap | gzip -1` on the phone, lossless, ~0.5 s per frame (PNG 0.82 s, raw 1.06 s: USB 2.0); `wait_stable` prefetches the next frame while recognising the current one (~0.9 s for a still board).
- Recordings (not committed), each with PNG frames and `video/*.mp4` (+ `*.stable/` extracted stable frames): `samples/20261111_151737/` and `samples/20261111_152225/` (first account, levels 22–26), `samples/20261111_201910/` (second account, levels 1–20 with tutorials).
- Replay: 181/276 human moves explained on levels 1–20, 140/190 on the first account. Most of the rest are special activations, which can't be matched cell by cell (unknown refills cascade).
- Done in session 3: cones, walls, portals, "+5 ⏱" pieces, white tile layers (1/2/3 hits), timed levels, moves/timer digits, goal badge counts and done ticks, glove boosters (counts, simulation, `--boosters`, `glove_plan` may set up combos), rocket direction fix, confirmed creation shapes, look-ahead bounded by moves left, win bonus, run log (`debug/run_<ts>/`: every frame + decision), strict stability, propeller targets. 72 tests.
- **Session 5 (2026-11-12): first live swipe** (`--max-moves 1`, `debug/run_20261112_133503/`): the swipe landed and the game took it (moves 25 → 24). Xiaomi "USB debugging (Security settings)" is on (`getprop persist.security.adbinput` = 1). Fixed: 3-digit goal badges (134 read as 3). New `--confirm` mode: hint, then the move only after Enter / `debug/go` (Claude creates `debug/go` when the user says "так" in chat; `q` in it quits); a hand move by the player is noticed.
- **2026-11-12 ~13:58: first level won fully live** (level 45, ice 134, 2 moves to spare; `debug/run_20261112_134652`, `_135115`, and the run after; video `samples/20261112_bot2/video/`, win screen `samples/20261112_bot2/win_level45.png` with the "До головного меню" button). Two valid swipes were ignored by the game (no animation, counter kept; plain `input swipe`, both while the game's idle hint pulsed) → swipes are now `input motionevent` DOWN, hold 0.12 s, 3 MOVEs, UP (`device.swipe_cmd`); all later swipes taken. If board + move counter are unchanged after a swipe the bot retries once, else stops.
- **Live 2026-11-12 afternoon:** levels 22, 23 (2nd account) and 46 won by the bot alone (`--max-moves 60 --no-flow`, user pressed "Грати"). ~7.8 s per move (bot: wait 0.7 + think 1.1 + gesture 0.6 s; the rest is game animation + post-move stability check). Fixed: crate-split grid (diagonal bars cut a piece in two blobs), chaotic false flow (`flow.plausible`), double stability wait after own move.
- **Gloves tested live 2026-11-12** (`tools/glove_test.py hook|jab|uppercut [--dry-run]`, ice level, user's request): all three work — button + cell taps, count plates 5→4 / 2→1 / 5→4, ice −8 / −4 / −9 vs simulated −8 / −3 / −8. Fixed meanwhile (same day): jelly around white tiles (thin orange edge, threshold 0.06) and under crates (`solver.reconcile_jelly`, by the badge count).
- **(done, see above) jelly hidden cells (user, level 46):** the last uncovered jelly cell sat under a white tile; the bot thought it was the cell under a rocket (a special's sprite hides the jelly rim) and claimed "this move wins" twice in vain. Fix: jelly status of cells under specials / white tiles / crates = unknown; if visibly uncovered cells < badge count, the rest hide among unknown cells → no `wins` claim, value moves that hit those cells.
- **Thick ice (user):** done in session 5 (commit 14d5d10): 2-hit ice has a paler smooth rim (`classify`: `ring.mean_s(ICE2_HUE) < ICE2_SAT_MAX`, light theme only), `ICE2` layer; the first hit cracks it (`solver._crack_ice`), each hit = 1 goal unit; a crate on ice takes the first hit. Level 45: thin + 2×thick = badge on every frame.
- **First live dry run done** (`debug/run_20261111_224629/`: 17 decisions on a jelly level, user played): screen kinds, grid, goal + badge counts, moves counter all fine on the live game. Found and fixed: a long special chain outlasted `stable_timeout` and a mid-explosion frame was used → `wait_stable(strict=True)` returns None and the loop waits. The last non-jelly cell was reached by the user with a propeller → propeller targets are now simulated (`solver._prop_fly`: each part hits the cell most useful for the goal; user: "the propeller always flies where it helps us").
- **Session 4 (2026-11-12): ~25 levels played by the user following the hints** (`debug/run_20261112_*`, video `samples/20261112_bot/video/`, 32 clips). Fixed from them: idle-hint pulse stability, portal islands side by side, special↔item swap illegal, bomb+bomb 7×7, checkerboard pitch, ball+ball jelly (cautious), flow levels (wave), early gloves, green cages shifting the grid, caged specials. Monte Carlo tried, no gain (off). Still no live swipes.
- **Session 5 summary (2026-11-12):** bot plays live alone: won levels 45, 22, 23, 46, 47, 48 (1st and 2nd account; user taps "До головного меню" + "Грати" between levels). Run: `.venv/bin/python -u -m bot.main --max-moves 100 --boosters`. ~7-8 s per move (wait 0.7 + think 1.1 + gesture 0.6 s, rest = game animation + post-move stability check). Also done: `--confirm`, 3-digit badges, finger-like swipe, thick ice + crate on ice, crate-split grid, flow plausibility, jelly at white tiles / under crates, think less at the end (instant win move, depth 2 when ≤3 units left), gloves tested live (`tools/glove_test.py`), stuck-glove rule ≥4 units (`--boost-stuck-min`) and cooldown.
- Last level of session 5 hung: explained and fixed in session 6 (see below).
- Videos: all session 5-6 bot clips pulled to `samples/20261112_bot3/video/` (not replay-checked yet).
- **Session 6 (2026-11-12 evening):** session-5 hang explained (jelly glare + portal glow: 3-5 % of a still board changes; fixed by a 3rd stability tier `stable_diff_busy` 8 % with 4 equal states) and diagnostics (`wait_NN_a/b`, `screen_NN_<kind>` frames in the run dir). `--auto-next N`: on a verified win screen (`screen.win_button`: "Чудова робота!" template `bot/data/win_title.png` + red button, never the dimmed loss dialog with «Грати ще») taps «До головного меню», then «Грати» in the menu (`screen.play_button`) only after such a win; the first level is opened by the user. Won 3 levels in a row with it on the 2nd account. Losses: (1) ice under a white tile — `solver.reconcile_ice` (badge > visible ice and blockers ≤ missing → ICE layer under each blocker; a blocker shields its ice: video showed the tile broken, ice left); (2) a "drop" goal of two small item cards read as unknown (logo-part threshold), bot played 70 moves blind → threshold fixed and **no moves without a recognised goal** (user). Gloves: user — glove boosters are NOT the prize gloves; if moves can finish, no gloves, else use them: `--boost-moves 3` (was 1). Zero gloves show grey "0" plates (read correctly). Speed: recognition cached, frames written in a thread, **speculative search** (the move for the previous identical frame is searched while wait_stable takes the confirming frame; used only if all search inputs match). Speed changes are tested offline only (mocked main loop), not live yet. Lives: hearts N/3 in the menu, a loss costs one (1st account at 0/3).
- **Session 6, later (2026-11-12 18:00-18:55, 2nd account):** the session-6 code played levels 27–40 live with `--auto-next`, no loss, ~1 min 50 s per level, ~6 s per move (speculative search works live: "думав 0.0"). Fixed during the run: ball on a portal cell flipping BALL/SPECIAL (green threshold 0.03); **special ↔ cone swap illegal** (the game ignored a ball↔cone swipe twice → bot stopped; now it taps the ball); win-screen check crashed on a non-portrait frame (screen off); `flow_from_times` KeyError; first flow check waits for 4 s of stream (restart mid-level on a snake level: wave caught within 3 s, map mostly right, a few wrong arrows at the right edge); **phone heat** (45 °C): the FrameRing stream now runs only between levels and until the level's flow is known (`FrameRing.pause/resume`, verified live: phone screenrecord closes), and it is closed at exit (`atexit`); the phone video loop is optional. **Hang:** the solver spun for minutes inside `gravity()` on a two-island portal level (py-spy dump; state not saved, not reproduced) → caps: gravity passes 4·R·C, cascade rounds 60. Root cause still unknown — find it if it shows again (py-spy is in the venv: `.venv/bin/py-spy dump --pid <bot pid>`). 2026-11-13: the hang run is `debug/run_20261112_184707` (frame 0004 saved, no decision), but that frame searches in 0.2 s even on the old code → most likely the *speculative* search on an unsaved mid-animation frame hung (main search waits on `solver_lock`). Found and fixed one way to spin: a closed portal ring (`solver._portal_feeds` breaks it). Any search > 5 s now dumps `slow_<time>_<main|spec>.png/.pkl` (frame + search inputs) into the run dir — repro offline from the .pkl.
- **Session 7 (2026-11-13, night):** fixes: jelly hidden under specials (`reconcile_jelly`), closed portal rings (`_portal_feeds`), slow-search dump (`slow_*.png/.pkl`), propeller prefers plain goal cells over specials, "wins" claim re-checked with other propeller tie-breaks (false claims 11 → 6 of the logs), dark grey ✥ boxes = holes (`a_inert_boxes.png`). Tools: `tools.logcheck` (every logged move: simulated vs real goal units), `tools.screen_tap` (screen kind + marked button, taps only with `--tap`), `tools.speedtest` (no touches). `--fast-swipe` (sendevent) is NOT possible on the Xiaomi (no write access to /dev/input/event5); scrcpy control socket is the next idea (user agreed "later"). Live: 3 + 2 levels won, no loss, account at level 60 (menu), lives 3/3. Phone reaches 44 °C (charging from the AC adapter + screenrecord) — video loop with heat control: scratchpad `vidloop_cool.sh` (stop 43 °C, resume < 40 °C).
  **Next:** `tools.logcheck` on 731 moves: 61 % as simulated, 18 % more (refills), **21 % less** — worst on jelly levels (6-16 cells short), most likely special blasts spreading jelly too far (`BLAST_JELLY`); check `run_20261112_165328/0075`, `run_20261113_015422/0081`, `/0037` first.
- **Prize popup (2026-11-13):** collecting 100 prize gloves gave a ticket; its dialog after a win was taken as a loss dialog → bot stopped (safe, level 84 was won). Prize gloves (user): +1 per won level, also from daily gifts; a ticket every 50 (next at 150, ~50 levels away, sooner with gifts) — the bot will stop there again; the user closes it and opens the next level. Prize gloves ≠ the glove boosters used on levels. Frame of that dialog not saved yet — save one to teach `screen` (never tap it blind).
- **Specials for jelly (2026-11-13, level 87 lost: jelly only under a ball, 91 on 20 moves):** a ball spreads jelly over the colour it clears in any case (user; level 87: a tap gave +13; `BALL_JELLY`). `solver.jelly_potential` now counts, at any stage, the uncovered cells the specials on the board could cover later (rocket line / bomb 3×3 with jelly in it, propeller on jelly 2, ball: uncovered cells of its best colour), 30 per cell (60 with ≤8 left). `tools.bench` 10 jelly boards × 3 seeds, 8 moves: 1178 vs 1153 units, wins 9 vs 10. Depth 5 tried: 30 s per move (beam 8), 5 s (beam 5) — too slow, stays 3.
- **Jelly endgame (2026-11-13, level 86 lost: 4 corner cells, 12 idle moves):** with ≤8 uncovered cells a special that could later cover them (propeller/ball on jelly: 2 cells; rocket whose line holds them; bomb next to them) adds `V_POTENTIAL` 60 per cell (`solver.jelly_potential`, user: prefer a propeller, else a rocket/bomb that covers the cells, or a ball). On level 86 itself no 3-move plan builds such a special, so it would not have saved that level.
- **TODO for the next session (promo ends 2026-11-29):**
  0. Live runs: `.venv/bin/python -u -m bot.main --max-moves 3000 --boosters --auto-next N 2>debug/bot_stderr.txt` (keep stderr!), user opens the first level; watch phone temperature (`dumpsys battery`). 2nd account was playing level 40 at the end of session 6. Pull + check videos on the phone (`samples/20261112_bot3/video/` has 40 so far). Remaining bot overhead per move ≈ 1.5-2 s over the game's 2-4 s animation; next candidates: fewer `input motionevent` calls per swipe (each ~0.1-0.15 s), ring-stream settle detection (offline estimate: only ~0.2 s more unless strictness drops).
  0a. **Speed (2026-11-13, prepared offline, phone not connected):** `--fast-swipe` (`cfg.swipe_mode = "sendevent"`, `device.sendevent_swipe_cmd`: same hold/3-move gesture as raw MT protocol-B events on the touchscreen node found by `getevent -pl`; taps too; a retry after an ignored swipe always uses `input`). First run `python -m tools.speedtest` (no touches): screenshot breakdown, `input`/`sendevent` start-up cost, touch node writable? Then one live move `--max-moves 1 --fast-swipe` only with the user's go-ahead. Expected −0.4 s/move.
  1. **Start:** `adb devices`; video loop (see Recording below, file prefix `npgame_bot_`); bot `--max-moves 100 --boosters`; user opens levels.
  2. Analyse the hang above; pull + check the 29 videos (e.g. `tools.replay` on them).
  3. **Speed (main gain, ~1-1.5 s/move):** detect the end of animations from the `FrameRing` H.264 stream (10+ fps) instead of 2-3 screenshots, then one screenshot for recognition. First measure internal cascade pauses on recordings (started: scratchpad script `gaps2.py`, decode with `-vf fps=30`; screenrecord is VFR; the game's idle hint pulses 0.5-1.7 % of the board every ~2 s, cascades 5-40 %) so a pause inside a cascade is never taken as "settled". Also: think in parallel with the last check; faster gesture (keep the 0.12 s hold).
  4. **Level transitions** for unattended play: tap "До головного меню" on the win screen (`samples/20261112_bot2/win_level45.png`) and "Грати · Рівень N" in the menu (button bottom centre, ~y 0.88); level loading screen "Завантаження…" in between. Never retry a lost level.
  5. Gloves: user asked whether glove boosters are the same as the menu "🥊 22/50" prize gloves (if so, never spend them for speed) and about the daily mission "Використай 1 бустер". Ask before changing glove rules.
  6. (done 2026-11-13) Jelly under specials: `reconcile_jelly` marks crates, then special cells covered while visible uncovered cells > badge.
  7. Later: dome dispenser; ball+ball jelly rule; Monte Carlo stays off.
- Monte Carlo refills were tried (2026-11-12, `solver.mc_best_move`, off by default, `--mc SECONDS`): `tools.bench` (recorded boards played 6 moves with seeded random refills) — mode "full" 787 vs plain 854 goal units (13 boards × 3 seeds), mode "luck" 1949 vs 1912, wins 9 vs 9 (6 boards × 8 seeds), and "luck" lost 2 of 8 sure wins on `run_20261112_012808/0007`. No gain → plain search stays. Tag `old-search` = last commit before it.
- Hint picture `debug/latest.png`: red arrow = swipe from tail to head, red circle = tap a special, yellow ring on a glove button + arrow to a cell = glove. Analyse a run with `debug/run_<ts>/log.txt` + frames (`tools.replay <run dir copied as *.stable>`); player move timing is logged ("Гравець походив: …").
- Stability: the game pulses its own move hint when the player idles and portals glow (0.5–1.7 % of the board keeps changing) → diff < `stable_diff` 1.5 % needs 2 equal recognised states, < `stable_diff_noisy` 2.5 % needs 3. Second dry run (2026-11-12): user won a jelly level following the hints (`debug/run_20261112_011307/`).
- Taps/swipes go through one persistent `adb shell` (`device.Shell`, idea from the Subway Surfers bot repo): 3 ms vs 58 ms per action on the phone; every command is waited for (`echo marker $?`), a dead shell is reopened, a command is resent only if writing it failed (a repeated swipe would undo the move). Rollback tag `before-adb-shell`. Not yet used for a real swipe.
- Phone uses gesture navigation (`navigation_mode 2`): a swipe starting near a side edge may be taken as Back. `device.safe_swipe_points` starts a swap on the cell nearer the middle and shifts outer-column swipes 0.3 pitch inwards (outer cells at 93–95 px, edge zone ~72–96 px).
- `README.md` (English, for a friend; `AGENTS.md` points other coding agents to README + CLAUDE.md): install (phone developer mode, adb, ffmpeg, Python 3.11+), hint mode, reading `latest.png`, live mode warning. Keep it in sync when CLI flags change.
- Stopping the bot: `kill -INT <pid>`; find it with `pgrep -f "m bot.main --dry-r[u]n"` (the bracket keeps pgrep from matching its own shell).
- Not modelled: dome dispenser (known next item), Monte Carlo refills; ball combos are approximate.

### Recording a human session

Run both in the background, user plays, then stop:

```bash
.venv/bin/python -u -m tools.capture --all                     # PNG frames → samples/<ts>/
# video: loop `adb shell screenrecord --time-limit 175 --bit-rate 12000000 /sdcard/npgame_NN.mp4`
# stop video:   adb shell 'for p in $(pidof screenrecord); do kill -2 $p; done'   (plain pkill → "Operation not permitted": it matches com.miui.screenrecorder)
# stop capture: kill -INT <pid>   — never `pkill -f "tools.capture"` from a shell whose own command line contains that string (kills itself)
# then adb pull /sdcard/npgame_*.mp4 samples/<ts>/video/ and adb shell rm them
```

## Language

- Talk to the user in **Ukrainian**.
- Write CLAUDE.md, memory files, plans and new code comments/docstrings in **English** (saves tokens; user's request). Existing Ukrainian comments may stay until a file is touched anyway.
- User-facing CLI output and commit messages stay **Ukrainian**.

## Hard constraint

Game attempts and per-level moves are limited. **Never run live swipes to test something.** Calibrate offline on frames (`tests/data/`, `samples/`, `tools.replay`); on the phone use `--dry-run` first. Live runs only with `--max-moves N` and the user's explicit go-ahead. On a lost level the bot must stop, never start a new attempt.

## Git

- One commit per feature/fix, right after tests pass, then `git push`. Remote: `dilchyshyn/np-game-bot` (private).
- Gate commits on the real pytest exit code: `pytest -q && git commit ...`. Never pipe pytest into `tail` in that chain — it swallows the exit code (already caused one commit with a failing test).
- Not committed: `samples/`, `debug/`, `config.toml`. Reference frames for tests live in `tests/data/`.

## Commands

```bash
.venv/bin/python -m pytest -q                          # all tests (113)
.venv/bin/python -m pyflakes bot tools tests           # lint
.venv/bin/python -m tools.capture --all                # record frames while a human plays → samples/<timestamp>/
.venv/bin/python -m tools.overlay samples/**/*.png     # recognition + chosen move drawn → debug/
.venv/bin/python -m tools.replay <video.mp4 | frames_dir> [--show N]   # simulator vs. real human moves
.venv/bin/python -m bot.main --dry-run                 # hints only, no swipes (debug/latest.png)
.venv/bin/python -m bot.main --max-moves 3             # live moves (only with permission)
```

Environment: Fedora/Wayland, Python 3.15 in `.venv` (deps: opencv-python-headless, numpy, pytest, pyflakes, yt-dlp); system `adb` and `ffmpeg` (flow wave stream, replay). No 3.15 wheels for `pyyaml` → config is `tomllib` (`config.toml`, optional). No `mss`/PyAutoGUI (Wayland) — ADB only. OpenCV cannot decode AV1: read video via `ffmpeg` (`tools/replay.frames_from`), not `cv2.VideoCapture`. Tesseract not installed and not needed.

## Pipeline

`device.wait_stable` → `grid.detect_grid` → `classify.classify_cells` → `goal.read_goal` → `solver.best_move` → `device.swipe`

- `bot/device.py` — ADB screencap/swipe. Stability = few changed pixels inside `board_roi` **and** identical recognised state on two consecutive frames (ice glints add pixel noise; cascade tails change state; the mascot above the board animates constantly).
- `bot/grid.py` — lattice pitch/phase from saturated piece blobs (jelly hue 6–17 masked out — it glues blobs), then every lattice node in `board_roi` tested for "not background" (dark theme) or "inside the outline and not an enclosed hole" (light theme, `Grid.light`). Pitch differs per level; boards can be several islands — don't filter nodes by connectivity.
- `bot/classify.py` — hue features: cell centre = content, cell rim = layers (ice, cage, jelly). Hue bands documented at top of file.
- `bot/goal.py` — goal from icons in the «Цілі» panel by hue (no OCR): colours, `ice`, `jelly`, `drop` (NP-logo item must reach the bottom; solver cell type `ITEM`, collection rule is an assumption). The periwinkle counter badge is read (`Goal.left`); a done goal keeps its icon and gets a green tick badge (`Goal.done`).
- `bot/solver.py` — `State` (`t` content, `ov` layers, `hp` blocker strength, `jelly`), `simulate`/`resolve`/`gravity`, beam search `best_move(depth=3, beam=8, moves_left=…)` (whole decision ≈0.55 s on a recorded frame), scoring `Events.value(goal, final)`; deeper levels use `Goal.after(events)`; a move completing all counted goals gets `V_WIN`. Rule switches: `LOCKING`, `SQUARES`.
- `bot/main.py` — loop; swipes only when `screen.classify_screen` says `game`; stops for good on a dialog (lost level) and when the board is unchanged after a swipe. Skips moves touching an untyped `SPECIAL` (possible misread; `--untyped-specials` allows them). Gloves only with `--boosters`, when ≤ `--boost-moves` (3 since session 6, user: finish without gloves if the moves can, otherwise use them; was 1) moves are left, the moves alone can't win (`solver.win_line`) and `solver.glove_plan` (beam search over glove sequences; a glove may set up a combo) finds gloves + the remaining moves that win. User (2026-11-11): spend as many gloves as needed, but only as a last resort (`--boost-max`, default 0 = no cap).
- `bot/digits.py` (moves/timer), `bot/boosters.py` (glove buttons and counts).
- `bot/flow.py` — flow levels (2026-11-12): pieces run sideways (snake: top rows →, passage ↓, bottom rows ← to an exit at the bottom left; items must reach the exit). The game shows the direction as a wave of growing cells at the level start (and from time to time, user). `device.FrameRing` keeps the last 8 s of an `adb exec-out screenrecord` H.264 stream (quarter size, runs alongside the phone recording loop); on the first 3 decisions of a level `flow.detect_flow` fits the wave's arrival times → `State.flow` (cell → direction); a top-down wave = ordinary level (None). `solver._gravity_flow`: empty cell takes from its predecessor (the one in line first), cells without a predecessor get refills, items leave where the flow leaves the board. Checked on `npgame_bot_20261112_021059.mp4` 84–89 s only; merge rules at the corners are guesses. `--no-flow` disables.
- Gloves earlier (`--boost-stuck 3`): if 3 hints in a row score no goal unit and a glove does (jelly only in side columns: a hook tapped on a jelly cell spreads it along the row), the glove is suggested at once. Glove hints are drawn on `latest.png` (ring on the button, arrow to the cell, hit cells framed).
- `tools/bench.py` — offline policy benchmark: recorded boards played forward with seeded random refills (`--only plain,full,luck`).
- `tools/replay.py` — finds the human move between stable states, compares simulated vs. real board on known cells, lists top mismatches.

## Simulator rules

Inferred from videos, checked with `tools.replay`; recheck all on the user's recordings:

- match = line of 3+ or 2×2 square (`SQUARES=True`; 72/105 transitions explained vs 69/105 without — weak evidence); line 4 / square / L-T / line 5 create a special piece;
- ice is a **floor layer** of the cell: the piece on it swaps and falls normally, the ice stays; a match on the cell breaks it (43/56 explained vs 36/56 with ice locking; humans swapped iced pieces 7 times);
- cage **locks** the piece (no swap, no falling), still matches; a match removes it with the piece (`LOCKING=CAGE`; 15/29 vs 5/29 without locking);
- jelly **spreads**: if any cell of a match has jelly, the whole match gets jelly (goal = cover N cells);
- a match hits adjacent blockers by 1 (stone 1 hp, striped block/crate 2 hp, ice block 1 hp and counts as ice); a broken blocker leaves an empty cell that pieces fall into;
- falling is vertical only, never through holes; refills from the top are `UNKNOWN` and match nothing.

Costs (user, 2026-11-11): **every swipe spends a move, even one that matches nothing**; tapping a special spends a move too. So a wrong swipe is never free — the bot must only make moves the simulator is sure are valid.

Glove boosters (three buttons under the board, limited counts, e.g. 4/5/2): counts are **per account, not per level** (0 = none left) — a scarce resource; use only with `--boosters` and only to avoid losing a level. From the level 1 tutorial (`samples/20261111_201910/video/npgame_01`, 41–47 s): **left = Hook** ("Хук справа звільнить весь рядок") clears a row, **middle = Jab** ("Джеб звільнить потрібну клітинку") clears one chosen cell, **right = Uppercut** ("Аперкот звільнить весь стовпець") clears a column. Modelled (`bot/boosters.py`, `solver.apply_glove/best_glove`): tap the glove, then a cell; no move spent; jelly spreads only from a jelly tap cell (user). Counts read from the plates under the buttons. Replay of 10 recorded uses: glove 0.85–1.00 vs best plain move 0.56–0.99. Bot uses one only with `--boosters`, when ≤2 moves / ≤10 s are left and the best move can't finish the goal.

Second account recording `samples/20261111_201910/` (levels 1–20, tutorials, light theme), user notes:
- level 2: orange "energy" cells goal (jelly-like, "Заряджай усі клітинки енергією доставки");
- level 3 tutorial: "more than 3 parcels → postal booster" (shown with a plus/T shape);
- **timed levels** (e.g. level 7): header "Час 01:14" instead of "Ходів"; moves unlimited; timer runs always (also during animations) → bot must be fast (low depth, no idle waits); pieces with a "+5 ⏱" badge add 5 s;
- white bubble-wrap tiles: blockers hit by adjacent matches; hits = 1 + yellow-black tape + steel grating (user; `classify.tile_hp`, level 9). Ice can hide under them (level 9) — with an ice goal a blocker hit scores 60;
- **cones** (`CONE`, done): swappable like a piece, never match, one hit removes them, fall like pieces (replay 181 vs 178). A dome dispenser sits above some boards: its picture shows what drops out next; when the cell below frees up that item drops and the dome shows the following one (user) — a *known* refill, not UNKNOWN (not modelled);
- **walls** (done): thin red bars between cells, no swap across (user); replay says they neither cut matches nor stop falling;
- **portals**: two-island levels with red arrows under the upper island's columns and over the lower island's — pieces (and the NP item) fall from the bottom of one island into the top of the other. Modelled (`State.portals`, exit → entry; also side-by-side islands, test `portal_islands.png`);
- "+5 ⏱" pieces on timed levels: a coloured piece that adds 5 s when it disappears in any way (match, blast…) (user); currently misread as SPECIAL;
- replay on levels 1–20: 181/276 human moves explained (old account videos: 140/190).

Special pieces — as told by the user (2026-11-11; same family as Royal Match), verify on the videos before relying on details:

- activation: swipe with a neighbour **or tap** the piece;
- rocket (blue cylinder with red cones): clears its row or column — direction = where the sprite points; jelly anywhere on its path → the whole path gets jelly, even if the rocket itself is off jelly (user 2026-11-13);
- propeller (red three-blade): clears only its own cell (no cross around it, user 2026-11-13, `PROP_CROSS`), splits in two, each flies to wherever it helps most (goal cells), not random;
- bomb (barcode-scanner gun sprite): 3×3; jelly anywhere in its square (3×3, 7×7 for bomb+bomb, also rocket combos) → the whole area gets jelly (user 2026-11-13, `_jelly_in`);
- colour ball (rainbow disc with a star): removes one colour (assumed: colour it is swapped with);
- combos: bomb+bomb = **7×7** around the target cell (seen on `samples/20261112_bot/video/npgame_bot_20261112_013204.mp4` 8.75 s); propeller+propeller = two propellers, each splitting as usual; ball+ball clears the whole board (video `npgame_bot_20261112_020213` 102.5 s) but jelly reached only 13 of 27 uncovered cells (rule unknown; modelled cautiously: jelly only on the most common colour, user's choice). Ball + special (user, 2026-11-13): every piece of one colour becomes that special (rockets keep the swapped rocket's direction) and fires; which pieces the game picks is still unchecked on video (27 ball combos listed in run logs, video clock offset). Ball + propeller: each target cell gets at most one propeller (a 2-hit tile can't take two). Propeller + bomb/rocket: both halves carry the special (user). Other combos assumed as in Royal Match (rocket+rocket = row+column, rocket+bomb = 3 rows + 3 columns, propeller carries a rocket/bomb, ball+X turns a colour into X).
- creation shapes **confirmed by replay** of all recordings: line 4 → rocket **across** the line (horizontal 4 → vertical rocket 18×, vertical 4 → horizontal 10×, never along), 2×2 → propeller (18× vs bomb 1×), L/T of 5 → bomb (5× vs propeller 2×), line 5 → ball (5×). Explained-move counts can't judge special effects (refills after a blast are unknown and cascade), so effects were checked as changed-cell rates: bomb 3×3 inside 0.83 vs 0.08 outside (17 uses); rocket column 0.61 / row 0.73 vs 0.15 outside (52 uses, mostly the whole line). Propeller/ball: not checkable this way.

Known gaps: ball combos are approximate (most common colour); blast on a cage: breaks only the cage, the piece/special stays and its cell gets no jelly (user 2026-11-13, `BLAST_KEEPS_CAGED`); dome dispenser not modelled; refills are UNKNOWN (no Monte Carlo).

How to test a rule hypothesis: add/flip a switch in `solver.py`, run `tools.replay` with both values (a small script that sets the module constant and calls `tools.replay.replay`), keep the one that explains more transitions; put the numbers in the commit message.

## Calibration

Thresholds and screen regions (`board_roi`, `goal_roi`, as screen fractions) were tuned on iPhone video 888×1920. For the Android phone: check `adb exec-out screencap` latency and resolution, record with `tools.capture --all`, check with `tools.overlay` / `tools.replay`, adjust `config.toml` or hue bands in `classify.py`, add one frame per level to `tests/data/` with a reference board in `tests/test_vision.py`. After any recognition change run `tests/test_vision.py` (reference boards for levels 1, 5, 9, 12, 17).

## Roadmap

1. Phone: connect, measure screencap latency (>~0.5 s → `screenrecord`/`scrcpy`), user records 2–3 levels, calibrate for Android.
2. Replay on user's recordings → fix rules (jelly spread, crate hp, diagonal falling near holes, which match makes which special, 2×2).
3. Read digits (moves left, goal counters) via digit templates from frames → ignore finished goals, endgame play.
4. Distinguish special types (H/V rocket, propeller, bomb…) and model their effects and combos.
5. Monte Carlo refills instead of "UNKNOWN matches nothing"; offline benchmark (recorded boards + random refills, play to the end) to tune weights/depth.
6. Screen flow: tutorial tips, level start, win, loss (stop!), menu; boosters only with `--boosters`; ADB reconnect; move log.
7. Live tests with permission: `--dry-run` whole level → `--max-moves 3` → 10 → full level; short README.

Detailed version: `~/.claude/plans/pasted-content-id-728d-snuggly-falcon.md`.
