# AGENTS.md

Notes for coding agents (Cursor, Codex, Claude Code and others) working in this repository.

## Where to look

- **`README.md`**: installation and usage (phone setup, `adb`, `ffmpeg`, Python 3.11+, hint mode,
  live mode). To set the project up for a user, follow it step by step.
- **`CLAUDE.md`**: the developer handbook. Read it before changing code: architecture (pipeline
  `grid → classify → goal → solver → main`), simulator rules and how each was confirmed,
  calibration, current status and next steps.

## Quick commands

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q                       # all tests, no phone needed
.venv/bin/python -m pyflakes bot tools tests        # lint (pip install pyflakes)
adb devices                                         # the phone must show as "device"
.venv/bin/python -m bot.main --dry-run --boosters   # hint mode: debug/latest.png
```

On Windows use `.venv\Scripts\python` instead of `.venv/bin/python`.

## Rules

- **Never make live moves to test something.** Game attempts and moves are limited and a lost
  level is gone. Test offline on saved frames (`tests/data/`, `debug/run_*/`) and on the phone
  only with `--dry-run` or `--confirm` (each move waits for Enter). Live mode
  (`--max-moves N --boosters --auto-next N`) works (levels 27–40 won in a row on Nov 12), but only
  when the user asks for it. Gloves are scarce (per account): `tools.glove_test` only on request.
- Watch the phone's temperature in long live runs (`adb shell dumpsys battery | grep temperature`,
  tenths of °C): pause above ~43 °C.
- Lives (hearts, N/3 in the menu): a lost level costs one. Do not start a live run at 1/3 unless
  the user says so. After a stop on "Діалог поверх гри", look at the phone screen before any restart
  (it may be a real loss, or a prize-ticket window after a win).
- Run the bot with stderr kept (`2>debug/bot_stderr.txt`), never `2>/dev/null`: a crash must be
  explainable afterwards.
- Run `pytest -q` before every commit and commit only if it passes.
- After any change to recognition (`bot/grid.py`, `bot/classify.py`), run `tests/test_vision.py`.
  To fix a misread board, add the frame to `tests/data/` with a test.
- Calibrated on a 1220×2712 Xiaomi. On another phone, check recognition on that phone's frames
  first (`python -m tools.overlay <frames>` draws what the bot sees into `debug/`).
- `samples/`, `debug/` and `config.toml` are not committed.
- The bot's console output is in Ukrainian; code, comments and docs are in English.
