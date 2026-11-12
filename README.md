# Hint bot for the "Грай як чемпіон" game (Nova Poshta app)

The program watches the screen of an Android phone over a USB cable. It recognises the game
board (pieces, ice, jelly, cages, blockers, special pieces) and suggests the best move by drawing
an arrow on a picture. You make the move yourself.

The bot can also make the moves itself, but that mode is **not tested yet** (see below).

The bot's console messages are in Ukrainian; this README explains what they mean.

## Before you start

- **Only the hint mode is well tested.** The bot can be wrong on new kinds of levels. If a hint
  looks odd, don't play it.
- **Attempts and moves in the game are limited.** A lost level cannot be replayed.
- **Gloves (hook, jab, uppercut) are counted per account.** The bot suggests them only when they
  are really needed.
- **We have not checked whether the promo rules allow third-party tools.** Use at your own risk.
- **Tuned for a Xiaomi 2311DRK48G (1220×2712 screen).** On a phone with a different screen,
  recognition may work worse.

## What you need

| What | Why |
|---|---|
| A computer with Linux (tested on Fedora) or Windows (not tested) | the bot runs here |
| An Android phone with the game (inside the Nova Poshta app) | |
| A USB cable that carries data (not a charge-only cable) | connection to the phone |
| Python 3.11 or newer | the bot is written in Python |
| `adb` (Android platform-tools) | lets the bot see the screen and tap |
| `ffmpeg` | decodes video from the phone |
| `git` | to download the repository |

## Installation

### 1. Prepare the phone

1. **Turn on developer mode.** Settings → About phone → tap "MIUI version" / "Build number"
   7 times.
2. **Turn on USB debugging.** Settings → Additional settings → Developer options →
   **USB debugging**.
3. **Live mode on Xiaomi only:** in the same place also turn on
   **"USB debugging (Security settings)"**, otherwise the bot cannot tap the screen.
   Hint mode does not need it.
4. **Connect the phone with the cable.** The phone asks "Allow USB debugging?". Tap "Allow"
   (you can tick "Always allow").

### 2. Install the tools on the computer

**Linux (Fedora):**

```bash
sudo dnf install python3 android-tools ffmpeg git
```

**Linux (Ubuntu / Debian / Mint):**

```bash
sudo apt install python3 python3-venv adb ffmpeg git
```

**Windows** (not tested, should work):

1. **Python 3.11+** from <https://www.python.org/downloads/>. During setup tick
   **"Add Python to PATH"**.
2. **Git** from <https://git-scm.com/download/win>.
3. **adb:** download "SDK Platform-Tools for Windows" from
   <https://developer.android.com/tools/releases/platform-tools>, unzip it, for example to
   `C:\platform-tools`, and add that folder to the `PATH` environment variable.
4. **ffmpeg** from <https://www.gyan.dev/ffmpeg/builds/> ("release essentials"). Unzip it and add
   its `bin` folder to `PATH`.

Check that everything is installed: each command below should print a version, not an error.

```bash
python3 --version     # on Windows: python --version
adb version
ffmpeg -version
```

### 3. Download the bot and install its dependencies

```bash
git clone https://github.com/dilchyshyn/np-game-bot.git
cd np-game-bot
python3 -m venv .venv
```

Linux:

```bash
.venv/bin/pip install -r requirements.txt
```

Windows:

```bat
.venv\Scripts\pip install -r requirements.txt
```

> The repository is private. For `git clone` to work, the owner has to add you as a
> collaborator on GitHub (Settings → Collaborators).

### 4. Check that it works

```bash
adb devices
```

You should see a line like `DMOBBYNBM7V8SGQS	device`. If it says `unauthorized`, look at the
phone and tap "Allow".

Check that the bot is installed correctly (on the computer, no phone needed):

```bash
.venv/bin/python -m pytest -q            # Windows: .venv\Scripts\python -m pytest -q
```

It should end with `passed` and no `failed`.

## How to use it

### Hint mode (the main one)

1. Open the game on the phone and start a level.
2. On the computer, in the bot's folder, run:

   ```bash
   .venv/bin/python -m bot.main --dry-run --boosters
   ```

   (on Windows: `.venv\Scripts\python -m bot.main --dry-run --boosters`)
3. Open the picture **`debug/latest.png`**: it shows the hint and is updated after each of your
   moves. If your image viewer does not refresh it, open it again.
4. To stop the bot, press **Ctrl+C** in the terminal.

**Reading the hint picture:**

- **Red arrow:** swipe from the tail of the arrow to its head (swap the two pieces).
- **Red circle:** tap that special piece (rocket, bomb and so on).
- **Yellow ring on a glove button and a yellow arrow to a cell:** tap that glove, then that cell.
  The yellow frames show what it will clear.

The terminal shows the same move as text, for example `Хід 5: (3, 2) → (3, 3)` ("Move 5").
The first number is the row, the second the column, both counted from zero from the top-left
corner of the board.

Without `--boosters` the bot never suggests gloves.

### Confirm mode (the bot moves only after you say yes)

```bash
.venv/bin/python -m bot.main --confirm
```

The bot shows its move (console + `debug/latest.png`) and waits. Press Enter to let it make that
move, `q` + Enter to quit, or just make a move yourself on the phone: the bot notices it and thinks
again. Instead of Enter you can create the file `debug/go` (e.g. `touch debug/go`). Gloves are only
shown in this mode; tap them yourself.

### Live mode (the bot moves by itself)

```bash
.venv/bin/python -m bot.main --max-moves 100 --boosters
```

Tested on 7 levels (Nov 12): the bot played them alone, ~7-8 s per move. `--max-moves N` stops after
N moves in total (over all levels). Keep an eye on the screen. If a level is lost, the bot stops and
never starts a new attempt. Between levels it does not tap anything unless `--auto-next N` is given:
then after a win it taps "До головного меню" and "Грати" itself, for at most N next levels.
Without it, tap those two buttons yourself and the bot picks up the next level.

If a swipe is ignored by the game (board and move counter unchanged) the bot repeats it once; if
the board still does not change, it stops. Stop it any time with Ctrl+C.

### Testing one glove

```bash
.venv/bin/python -m tools.glove_test hook|jab|uppercut [--dry-run]
```

Shows where that glove would do the most for the goal and (without `--dry-run`) uses it once.

### Useful options

| Option | What it does |
|---|---|
| `--dry-run` | hints only, the bot taps nothing |
| `--boosters` | allow glove hints |
| `--boost-stuck 3` | use a glove if this many hints in a row make no progress on the goal (0 = only at the end of a level) |
| `--boost-stuck-min 4` | ...but only if the glove gives at least this many goal units |
| `--confirm` | show each move and make it only after Enter (or `debug/go`) |
| `--max-moves N` | live mode: stop after N moves |
| `--auto-next N` | live mode: after a win, start the next level by itself (at most N levels) |
| `--depth 3` | how many moves ahead to think (more = slower) |
| `--target red,ice` | set the level goal by hand if the bot reads it wrong |
| `--no-flow` | don't look for levels where pieces flow sideways |
| `--no-log` | don't save frames to `debug/run_<time>/` |

Full list: `.venv/bin/python -m bot.main --help`.

## Troubleshooting

- **`adb devices` shows nothing:** try another cable or port, check USB debugging, reconnect.
  On Linux: `adb kill-server && adb start-server`.
- **The bot keeps printing "Не екран рівня — чекаю…" ("not a level screen, waiting"):** open a
  level and make sure nothing covers the game (a notification, a chat bubble).
- **The bot prints "Ходів немає" ("no moves") or the hints are odd:** it misread the board.
  Note which level it was and send the frames from `debug/run_<time>/` (a frame of every decision
  plus `log.txt`).
- **Long pauses with "Поле ще рухається" ("board still moving"):** the bot waits for animations to
  finish. A few seconds is normal.

## How it works (for the curious)

```
phone screen ─adb─▶ find the grid ─▶ recognise cells ─▶ read the goal ─▶ simulate moves ─▶ hint / swipe
```

- `bot/grid.py`: finds a board of any shape.
- `bot/classify.py`: what is in each cell.
- `bot/goal.py`: the level goal and its counters.
- `bot/solver.py`: the game simulator (matches, falling, special pieces, jelly, portals, flow) and
  a search for the best move three moves ahead.
- `bot/main.py`: the main loop.

Developer details are in `CLAUDE.md`; notes for coding agents are in `AGENTS.md`.
