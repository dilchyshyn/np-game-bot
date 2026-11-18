"""Перевірка симулятора на записах реальної гри.

    python -m tools.replay samples/youtube/Dw8YclAe3HA.mp4     # відео (ffmpeg)
    python -m tools.replay samples/20261110_160000/             # кадри з tools.capture
    python -m tools.replay ... --show 5                          # детально 5 найгірших ходів

Для кожної пари сусідніх стабільних станів поля «до → після»:
  1. перебирає всі допустимі ходи в стані «до» і симулює кожен;
  2. хід людини = той, чий результат найкраще збігся з реальним «після»;
  3. рахує збіг лише по клітинках, які симулятор знає (без нових фігурок згори).
Також показує, чи збігся хід бота з ходом людини.
"""
from __future__ import annotations

import argparse
import subprocess
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from bot.classify import classify_cells
from bot.config import Config, load_config
from bot.device import frame_diff
from bot.digits import read_counter
from bot.experience import ExperienceStore
from bot.goal import Goal, read_goal
from bot.grid import Grid, detect_grid
from bot.learning import AdaptiveLearner, capture_move_context, verify_outcome
from bot.score import DEFAULT_WEIGHTS
from bot.screen import classify_screen, is_timed
from bot.solver import (BALL, BLOCK, BOMB, CAGE, CONE, EMPTY, ICE, ITEM, PROP, ROCKET_H, ROCKET_V, SPECIAL, UNKNOWN, Move,
                        State, best_move, find_moves, is_special, ranked_moves, reconcile_ice, reconcile_jelly)

L = "RYGBP"
SPECIAL_CODE = {SPECIAL: "S", ROCKET_H: "→", ROCKET_V: "↓", PROP: "✣", BOMB: "✹", BALL: "◎"}

# `adb shell screenrecord` on the user's phone (Xiaomi, 1220x2712) stores display-boosted colours:
# more saturated than `screencap`, enough to push blue pieces into the ice hue band. This matrix
# (BGR video -> BGR screencap, applied in linear light, gamma 2.2) was fitted on a video frame and
# the screencap of the same board; piece hues then match within 1-2 units.
PHONE_VIDEO_SIZE = (1220, 2712)
PHONE_VIDEO_FIX = np.array([[0.9209, 0.0762, 0.0149],
                            [-0.0013, 0.9807, 0.0318],
                            [-0.0085, 0.1823, 0.8307]], np.float32)
_DECODE = ((np.arange(256) / 255.0) ** 2.2).astype(np.float32)
_ENCODE = (np.linspace(0, 1, 4096) ** (1 / 2.2) * 255).round().astype(np.uint8)


def fix_phone_video(img: np.ndarray) -> np.ndarray:
    lin = _DECODE[img] @ PHONE_VIDEO_FIX.T
    return _ENCODE[np.clip(lin * 4095, 0, 4095).astype(np.uint16)]


def frames_from(path: Path, fps: float):
    """Кадри BGR із відео (через ffmpeg) або з папки PNG (у порядку назв)."""
    if path.is_dir():
        for p in sorted(path.glob("*.png")):
            if p.name.startswith(("wait_", "screen_", "slow_")):
                continue
            img = cv2.imread(str(p))
            if img is not None:
                yield p.name, img
        return
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=width,height", "-of", "csv=p=0", str(path)],
                           capture_output=True, text=True, check=True)
    w, h = map(int, probe.stdout.strip().split(","))
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"fps={fps}",
                             "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    size, i = w * h * 3, 0
    try:
        while (buf := proc.stdout.read(size)) and len(buf) == size:
            img = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            yield f"{i / fps:6.1f}s", fix_phone_video(img) if (w, h) == PHONE_VIDEO_SIZE else img.copy()
            i += 1
    finally:
        proc.kill()


def cell_code(s: State, r: int, c: int) -> str:
    v = s.t[r][c]
    ch = ("." if v is None else "_" if v == EMPTY else "#" if v == BLOCK else "?" if v == UNKNOWN
          else "N" if v == ITEM else "A" if v == CONE else SPECIAL_CODE[v] if is_special(v) else L[v])
    ch += "i" if s.ov[r][c] & ICE else "c" if s.ov[r][c] & CAGE else ""
    return ch + ("~" if s.jelly[r][c] else "")


def compare(pred: State, real: State) -> tuple[int, int, list[tuple[tuple[int, int], str, str]]]:
    """(збіглося, порівнювалось, розбіжності) по клітинках, які симулятор знає."""
    ok = total = 0
    diffs = []
    for r in range(pred.R):
        for c in range(pred.C):
            if pred.t[r][c] in (UNKNOWN, None):
                continue
            # спецфігурку після вибуху не моделюємо точно — її клітинку не оцінюємо
            if is_special(pred.t[r][c]):
                continue
            total += 1
            a, b = cell_code(pred, r, c), cell_code(real, r, c)
            if a == b:
                ok += 1
            else:
                diffs.append(((r, c), a, b))
    return ok, total, diffs


@dataclass
class Step:
    when: str
    move: Move | None
    ok: int
    total: int
    diffs: list
    bot: Move | None
    before: State
    after: State
    goal_before: Goal = field(default_factory=Goal)
    goal_after: Goal = field(default_factory=Goal)
    left_before: int | None = None
    left_after: int | None = None
    grid: Grid | None = None


def stable_states(frames, cfg: Config, every: bool = False):
    """Stable states: the same recognised state on two consecutive frames → (name, img, grid, state).
    `every` — the frames are already known to be stable (extracted earlier): take each one.

    Recognition is slow, so a frame is recognised only when it barely differs from the previous
    one (pixels in `board_roi`); mid-animation frames are skipped. The previous frame is then
    recognised lazily, so two quiet frames are still enough for a stable state."""
    def recognise(img):
        if classify_screen(img) == "menu":      # the menu picture yields a bogus "grid"; banners and hint
                                                # dialogs leave the board readable, keep them
            return None
        grid = detect_grid(img, cfg)
        if grid is None:
            return None
        s = classify_cells(img, grid, cfg)
        return (grid.rows, grid.cols, s.key()), grid, s

    pending = object()
    prev_img, prev = None, None
    last_emitted = None
    for name, img in frames:
        quiet = every or (prev_img is not None and frame_diff(prev_img, img, cfg.board_roi) < cfg.stable_diff)
        if not quiet:
            prev_img, prev = img, pending
            continue
        if prev is pending:
            prev = recognise(prev_img)
        cur = recognise(img)
        if cur is not None and (every or (prev is not None and cur[0] == prev[0])) and cur[0] != last_emitted:
            last_emitted = cur[0]
            yield name, img, cur[1], cur[2]
        prev_img, prev = img, cur


def stable_frames(path: Path, cfg: Config, fps: float):
    """Decoding and recognising a 3-minute video takes minutes, while rule and recognition
    experiments only need its stable frames. On first use they are saved (colour-fixed, lossless)
    to `<video>.stable/`; later runs read that folder. Delete it to re-extract."""
    if path.is_dir():
        is_pre_stable = path.name.endswith(".stable") or path.name.startswith("run_")
        yield from stable_states(frames_from(path, fps), cfg, every=is_pre_stable)
        return
    out = path.with_name(path.name + ".stable")
    if not out.exists():
        tmp = out.with_name(out.name + ".tmp")
        tmp.mkdir(exist_ok=True)
        for n, (name, img, _, _) in enumerate(stable_states(frames_from(path, fps), cfg)):
            cv2.imwrite(str(tmp / f"{n:04d}_{name.strip()}.png"), img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        tmp.rename(out)
    yield from stable_states(frames_from(out, fps), cfg, every=True)


def same_geometry(a: Grid, b: Grid) -> bool:
    return (a.rows, a.cols) == (b.rows, b.cols) and abs(a.ox - b.ox) < a.pitch * 0.3 \
        and abs(a.oy - b.oy) < a.pitch * 0.3


def replay(path: Path, cfg: Config, fps: float, depth: int) -> list[Step]:
    steps = []
    prev = None
    for name, img, grid, s in stable_frames(path, cfg, fps):
        goal_now = read_goal(img, cfg)
        s_rec = s.copy()
        reconcile_jelly(s_rec, goal_now)
        reconcile_ice(s_rec, goal_now)
        left_now = read_counter(img, is_timed(img))
        if prev is not None:
            p_name, p_grid, p_s, goal, p_left = prev
            if same_geometry(p_grid, grid):
                real = s_rec
                best = None
                for m in find_moves(p_s, goal):
                    ok, total, diffs = compare(m.after, real)
                    if total and (best is None or ok / total > best[1] / best[2]):
                        best = (m, ok, total, diffs)
                bot = best_move(p_s, goal, depth, cfg.beam, moves_left=p_left)
                if best:
                    steps.append(Step(
                        name, *best, bot=bot, before=p_s, after=real,
                        goal_before=goal, goal_after=goal_now,
                        left_before=p_left, left_after=left_now, grid=p_grid,
                    ))
                else:
                    steps.append(Step(
                        name, None, 0, 0, [], bot, p_s, real,
                        goal_before=goal, goal_after=goal_now,
                        left_before=p_left, left_after=left_now, grid=p_grid,
                    ))
        prev = (name, grid, s_rec, goal_now, left_now)
    return steps


def print_board(title: str, s: State) -> None:
    print(f"      {title}")
    for r in range(s.R):
        print("        " + " ".join(f"{cell_code(s, r, c):3s}" for c in range(s.C)))


def run_learning_evaluation(steps: list[Step], cfg: Config, depth: int, exp_dir: Path | None = None) -> dict:
    """Replay matched steps through AdaptiveLearner and evaluate behavior before vs after learning."""
    store = ExperienceStore(exp_dir)
    learner = AdaptiveLearner(store=store, learning_rate=cfg.learning_rate, enabled=True)
    matched = [s for s in steps if s.move and s.total > 0 and s.ok / s.total >= 0.85]
    outcomes = Counter()
    goal_errors = []
    accuracies = []
    pre_choices = []

    for s in matched:
        sig = (s.before.R, s.before.C)
        # Record baseline pre-learning move using DEFAULT_WEIGHTS
        base_m = best_move(s.before, s.goal_before, depth, cfg.beam, moves_left=s.left_before, weights=DEFAULT_WEIGHTS)
        pre_choices.append(base_m)

        ctx = capture_move_context(
            s.before, s.goal_before, s.move, grid=s.grid, level_sig=sig, moves_left=s.left_before
        )
        ep = verify_outcome(ctx, s.after, s.goal_after, moves_left_after=s.left_after)
        learner.update_from_episode(ep)
        outcomes[ep.outcome] += 1
        goal_errors.append(abs(ep.goal_error))
        accuracies.append(ep.cell_accuracy)

    changed_decisions = 0
    improved_score = 0
    for s, base_m in zip(matched, pre_choices):
        sig = (s.before.R, s.before.C)
        ranked = ranked_moves(
            s.before, s.goal_before, depth, cfg.beam, moves_left=s.left_before, weights=learner.weights
        )
        ranked = learner.adjust_moves_with_experience(
            s.before, s.goal_before, ranked, level_sig=sig, moves_left=s.left_before
        )
        post_m = ranked[0] if ranked else None
        if base_m and post_m and {base_m.a, base_m.b} != {post_m.a, post_m.b}:
            changed_decisions += 1
            if post_m.score >= base_m.score:
                improved_score += 1

    avg_acc = sum(accuracies) / max(len(accuracies), 1)
    avg_goal_err = sum(goal_errors) / max(len(goal_errors), 1)
    return {
        "episodes": len(matched),
        "outcomes": dict(outcomes),
        "avg_cell_accuracy": avg_acc,
        "avg_goal_error": avg_goal_err,
        "changed_decisions": changed_decisions,
        "improved_score": improved_score,
        "weights": learner.weights.to_dict(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--fps", type=float, default=4.0, help="скільки кадрів на секунду брати з відео")
    ap.add_argument("--depth", type=int, default=1, help="глибина пошуку для ходу бота (1 = швидко)")
    ap.add_argument("--show", type=int, default=0, help="детально показати N найгірших ходів")
    ap.add_argument("--learn", action="store_true",
                    help="навчити адаптивну систему на переходах і порівняти рішення до/після навчання")
    ap.add_argument("--experience-dir", default="",
                    help="тека бази досвіду для --learn (за замовчуванням data/experience)")
    args = ap.parse_args()
    cfg = load_config()

    all_steps = []
    pairs = Counter()
    for path in args.paths:
        steps = replay(path, cfg, args.fps, args.depth)
        matched = [s for s in steps if s.move and s.ok / s.total >= 0.9]
        ok = sum(s.ok for s in matched)
        total = sum(s.total for s in matched)
        same_bot = sum(1 for s in matched if s.bot and {s.bot.a, s.bot.b} == {s.move.a, s.move.b})
        print(f"{path.name}: переходів {len(steps)}, впізнано хід людини {len(matched)}, "
              f"збіг клітинок {100 * ok / max(total, 1):.1f}%, бот = людина {same_bot}/{len(matched)}")
        for s in steps:
            for _, a, b in s.diffs if s in matched else ():
                pairs[(a, b)] += 1
        all_steps += steps

    if args.learn and all_steps:
        exp_dir = Path(args.experience_dir) if args.experience_dir else None
        summary = run_learning_evaluation(all_steps, cfg, args.depth, exp_dir)
        print("\nАдаптивне навчання (підсумок):")
        print(f"  Опрацьовано епізодів: {summary['episodes']}")
        print(f"  Класифікація результатів: {summary['outcomes']}")
        print(f"  Середня точність передбачення поля: {100 * summary['avg_cell_accuracy']:.1f}%")
        print(f"  Середня похибка прогресу цілі: {summary['avg_goal_error']:.2f}")
        print(f"  Змінено рішень після навчання: {summary['changed_decisions']}/{summary['episodes']}")

    if pairs:
        print("\nНайчастіші розбіжності (передбачено → насправді):")
        for (a, b), n in pairs.most_common(15):
            print(f"  {a:4s} → {b:4s}  ×{n}")

    unexplained = [s for s in all_steps if not s.move or s.ok / s.total < 0.9]
    print(f"\nПереходів без пояснення (бустер, спецфігурка, хибне розпізнавання): {len(unexplained)}")
    for s in unexplained[:10]:
        rate = f"{100 * s.ok / s.total:.0f}%" if s.total else "немає ходів"
        print(f"  {s.when}: найкращий збіг {rate}")

    worst = sorted((s for s in all_steps if s.move), key=lambda s: s.ok / s.total)[:args.show]
    for s in worst:
        print(f"\n--- {s.when}: хід людини {s.move.a}->{s.move.b}, збіг {s.ok}/{s.total}")
        print_board("до:", s.before)
        print_board("симуляція:", s.move.after)
        print_board("насправді:", s.after)


if __name__ == "__main__":
    main()
