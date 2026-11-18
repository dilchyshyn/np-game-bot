"""Ігровий цикл.

    python -m bot.main --dry-run            # лише підказки (режим за замовчуванням): хід у консолі + debug/latest.png
    python -m bot.main --live --max-moves 3 # бот сам робить 3 ходи й зупиняється
    python -m bot.main --confirm            # підказка, а хід — лише після підтвердження (Enter або файл debug/go)
    python -m bot.main --target red,ice     # задати ціль вручну, якщо з екрана читається неправильно
    python -m bot.main --boosters           # дозволити рукавиці (за моделлю вартості, лише коли без них не виграти)
"""
from __future__ import annotations

import argparse
import atexit
from pathlib import Path
import pickle
import threading
from concurrent.futures import ThreadPoolExecutor
import select
import sys
import time

import cv2

from tools.overlay import draw, draw_glove

from .classify import classify_cells
from .config import ROOT, load_config
from .device import DeviceError, FrameRing, frame_diff, safe_swipe_points, screenshot, swipe, wait_stable
from .experience import ExperienceStore
from .flow import describe as describe_flow, detect_flow, scaled
from .boosters import NAMES, button, read_counts
from .digits import read_counter
from .goal import describe, parse_targets, read_goal
from .grid import detect_grid
from .learning import AdaptiveLearner, capture_move_context, verify_outcome
from .screen import classify_screen, is_timed, play_button, win_button
from .solver import (
    goal_units,
    mc_best_move,
    part_goal,
    ranked_moves,
    reconcile_ice,
    reconcile_jelly,
    untyped_special_moves,
)
from .strategy import BoosterCostModel, evaluate_booster_decision


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", default=True,
                    help="не свайпати, лише показувати хід (увімкнено за замовчуванням)")
    ap.add_argument("--live", action="store_true",
                    help="дозволити автоматичне виконання ходів на телефоні")
    ap.add_argument("--target", default="", help="ціль рівня через кому: red,yellow,green,blue,purple,ice,jelly,blocks")
    ap.add_argument("--confirm", action="store_true",
                    help="показати хід і зробити його лише після підтвердження: Enter у консолі або файл debug/go "
                         "(q — вийти); можна й походити самому на телефоні — бот це помітить")
    ap.add_argument("--auto-next", type=int, default=0,
                    help="після перемоги самому натиснути «До головного меню» і «Грати» — щонайбільше N "
                         "наступних рівнів (0 = ні). Після програшу бот однаково зупиняється")
    ap.add_argument("--max-moves", type=int, default=0, help="зупинитися після N ходів (0 = без ліміту)")
    ap.add_argument("--depth", type=int, default=0, help="глибина перебору (за замовчуванням з конфігу)")
    ap.add_argument("--mc", type=float, default=None,
                    help="секунд на випадкові нові фішки згори (Монте-Карло) на хід; 0 = вимкнути "
                         "(за замовчуванням 0 — вимкнено: в офлайн-тесті не дало виграшу; на рівнях на час завжди вимкнено)")
    ap.add_argument("--timed-depth", type=int, default=0,
                    help="глибина на рівнях на час (0 = як --depth; пошук ≤0.5 с, скриншот довший)")
    ap.add_argument("--boosters", action="store_true",
                    help="дозволити рукавиці: їх мало і вони на акаунт, тож лише коли без них програш")
    ap.add_argument("--boost-moves", type=int, default=3,
                    help="рукавиці — лише коли лишилось стільки ходів чи менше і без них рівень не виграти "
                         "(user 2026-11-12: if the moves can finish, no gloves; if they can't, use them — "
                         "deciding only before the last move was too late)")
    ap.add_argument("--untyped-specials", action="store_true",
                    help="дозволити ходи зі спецфішкою нерозпізнаного типу (за замовчуванням ні: це може бути хибне розпізнавання)")
    ap.add_argument("--boost-stuck-min", type=int, default=4,
                    help="рукавиця «коли застряг» — лише якщо дає щонайменше стільки одиниць цілі "
                         "(2026-11-12: два аперкоти по +2 желе за 3 ходи — марнування)")
    ap.add_argument("--boost-stuck", type=int, default=3,
                    help="рукавиця раніше: якщо стільки підказок поспіль не просувають ціль, а рукавиця "
                         "просуває (напр. желе лише в бічних стовпчиках), 0 = лише в кінці рівня")
    ap.add_argument("--boost-seconds", type=int, default=10, help="те саме для рівнів на час, у секундах")
    ap.add_argument("--boost-max", type=int, default=0,
                    help="скільки рукавиць щонайбільше витратити на рівень (0 = скільки треба для перемоги; "
                         "план довший — не чіпати жодної)")
    ap.add_argument("--no-flow", action="store_true",
                    help="не шукати хвилю напрямку течії (рівні, де фішки течуть убік, а не вниз)")
    ap.add_argument("--fast-swipe", action="store_true",
                    help="жест через sendevent прямо в сенсор (~0.2 с замість ~0.6 с); ще не перевірено наживо. "
                         "Якщо гра не прийме свайп, повтор іде звичайним жестом")
    ap.add_argument("--no-log", action="store_true", help="не зберігати кадри й рішення в debug/run_<час>/")
    ap.add_argument("--no-learn", action="store_true",
                    help="вимкнути адаптивне навчання та оновлення ваг під час сесії")
    ap.add_argument("--restore-weights", type=int, default=None, metavar="STEP",
                    help="відкотити ваги навчання до збереженого кроку (0 = базові ваги) і вийти")
    ap.add_argument("--experience-dir", default="",
                    help="тека бази досвіду (за замовчуванням data/experience)")
    return ap


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if args.live or args.confirm:
        # Explicit --dry-run on command line still overrides if both were passed?
        # No: --dry-run defaults to True unless --live or --confirm is explicitly provided.
        raw = sys.argv[1:] if argv is None else argv
        if "--dry-run" not in raw:
            args.dry_run = False
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    cfg = load_config()
    if args.fast_swipe:
        cfg.swipe_mode = "sendevent"
    exp_dir = Path(args.experience_dir) if args.experience_dir else None
    store = ExperienceStore(exp_dir)
    if args.restore_weights is not None:
        restored = store.restore_weights(args.restore_weights)
        print(f"Ваги відновлено до кроку {args.restore_weights}: {restored.to_dict()}")
        return

    learner = AdaptiveLearner(
        store=store,
        learning_rate=cfg.learning_rate,
        enabled=(cfg.adaptive and not args.no_learn),
    )
    cost_model = BoosterCostModel(
        cost_jab=cfg.cost_jab,
        cost_hook=cfg.cost_hook,
        cost_uppercut=cfg.cost_uppercut,
        max_boosters_per_level=args.boost_max,
        endgame_moves=args.boost_moves,
        endgame_seconds=args.boost_seconds,
        stuck_threshold=args.boost_stuck,
        min_stuck_progress=args.boost_stuck_min,
    )

    depth = args.depth or cfg.depth
    timed_depth = args.timed_depth or depth
    mc_budget = cfg.mc_budget if args.mc is None else args.mc
    fixed_goal = parse_targets(args.target) if args.target else None
    debug = ROOT / "debug"
    debug.mkdir(exist_ok=True)
    # every decision is kept (frame + what the bot said) so a run can be analysed afterwards
    run = None if args.no_log else debug / time.strftime("run_%Y%m%d_%H%M%S")
    if run:
        run.mkdir()
    step = 0

    def say(msg: str) -> None:
        print(msg, flush=True)
        if run:
            with open(run / "log.txt", "a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%H:%M:%S')} [{step:04d}] {msg}\n")

    last_recog = [None, None, None]          # img, grid, state of the last frame recognised

    def recognise(img):
        """Grid and state of a frame; the last one is cached (the stable frame from wait_stable was
        recognised there already: ~0.2 s saved per move)."""
        if last_recog[0] is not img:
            g = detect_grid(img, cfg)
            last_recog[:] = [img, g, classify_cells(img, g, cfg) if g else None]
        return last_recog[1], last_recog[2]

    def state_of(img):
        st = recognise(img)[1]
        return st.key() if st else None

    # frames and hint pictures are written in the background (~0.15 s per move)
    writer = ThreadPoolExecutor(1)

    def save(path, img, png=1):
        writer.submit(cv2.imwrite, str(path), img, [cv2.IMWRITE_PNG_COMPRESSION, png])

    parts_said = {}                         # level → board count already announced
    refused = set()                         # taps on a special the game ignored, this level only

    def inputs(img, st, flow):
        """Everything the move search depends on, read from one frame: (state with hidden jelly/ice
        and flow, goal, hidden-ice count, timed, moves/seconds left, depth, excluded cells)."""
        st = st.copy()                          # reconcile_* change it; the cached one stays as seen
        goal = fixed_goal or read_goal(img, cfg)
        reconcile_jelly(st, goal)               # jelly hidden under crates, judged by the badge count
        hidden = reconcile_ice(st, goal)        # ice hidden under blockers, judged by the badge count
        goal, parts = part_goal(st, goal)      # badge > open cells here: more boards follow
        if parts > 1 and parts_said.get(level_sig) != parts:
            parts_said[level_sig] = parts
            say(f"Рівень із кількох частин (~{parts}): желе треба більше, ніж клітинок на цьому полі — граю на закриття цієї частини.")
        st.flow = flow
        timed = is_timed(img)
        left = read_counter(img, timed)
        # a wrong swap costs a move: skip cells that are "some special" of unknown type (maybe a misread)
        exclude = (frozenset() if args.untyped_specials else untyped_special_moves(st)) | frozenset(refused)
        d = timed_depth if timed else depth
        # nearly done with moves to spare: 2 moves of look-ahead are enough and ~5x faster
        if not timed and left is not None and left >= 6 and goal.counted() and 0 < sum(goal.left.values()) <= 3:
            d = min(d, 2)
        return st, goal, hidden, timed, left, d, exclude

    def search(st, goal, timed, left, d, exclude, img=None, tag="main", level_sig_=()):
        # hang diagnostics: on 2026-11-12 the bot hung for minutes in the solver, most likely in a
        # speculative search on a mid-animation frame that was never saved. A search running over
        # 5 s now saves its frame and inputs (debug/run_*/slow_*.png + .pkl) for an offline repro.
        watch = threading.Timer(5.0, dump_slow, (img, (st, goal, timed, left, d, exclude), tag))
        watch.daemon = True
        watch.start()
        try:
            active_w = learner.active_weights(enable_structural=True) if learner.enabled else None
            if timed or mc_budget <= 0:     # timed levels: the clock runs while the bot thinks
                ranked = ranked_moves(
                    st, goal, d, cfg.beam, exclude,
                    moves_left=None if timed else left,
                    weights=active_w,
                )
                if learner.enabled and ranked:
                    ranked = learner.adjust_moves_with_experience(
                        st, goal, ranked, level_sig=level_sig_, moves_left=left
                    )
                return ranked[0] if ranked else None
            return mc_best_move(st, goal, depth, cfg.beam, exclude, moves_left=left,
                                budget=mc_budget, top=cfg.mc_top)
        finally:
            watch.cancel()

    def dump_slow(img, inputs_, tag):
        if run is None:
            return
        name = run / time.strftime(f"slow_%H%M%S_{tag}")
        try:
            if img is not None:
                cv2.imwrite(str(name) + ".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            with open(str(name) + ".pkl", "wb") as f:
                pickle.dump(inputs_, f)
        except Exception as e:                  # diagnostics must never stop the bot
            print(f"slow dump: {e}", file=sys.stderr)
        say(f"Пошук ходу триває понад 5 с — зберіг кадр і стан: {name.name}.png/.pkl")

    def spec_key(seen, st, goal, timed, left, d, exclude):
        return (seen, describe(goal), tuple(sorted(goal.left.items())), frozenset(goal.done), timed, left, d,
                exclude, st.key(), id(st.flow))

    # Speculative thinking (speed, 2026-11-12): while wait_stable takes the frame that confirms a still
    # board, the move for the previous (identical) frame is already being searched. The result is used
    # only if the confirmed frame gives exactly the same search inputs, so the move is the same one
    # the bot would find anyway; otherwise it is dropped.
    thinker = ThreadPoolExecutor(1)
    spec = {"key": None, "fut": None}

    def on_frame(img, diff):
        if diff >= cfg.stable_diff_busy or (spec["fut"] and not spec["fut"].done()):
            return                          # mid-animation, or still busy with an earlier frame
        if classify_screen(img) != "game":
            return
        g, st = recognise(img)
        if st is None:
            return
        args_ = inputs(img, st, flow)
        key = spec_key(st.key(), *args_[:1], args_[1], *args_[3:])
        if key != spec["key"]:
            spec["key"], spec["fut"] = key, thinker.submit(
                search, args_[0], args_[1], *args_[3:], img=img, tag="spec", level_sig_=level_sig or ()
            )

    moves_done = 0
    last_player_move = None
    last_left = None
    level_sig, flow, flow_checks = None, None, 0
    pending_ctx = None
    ring = None if args.no_flow else FrameRing(cfg)
    if ring:
        # the stream's screenrecord kept running on the phone after Ctrl+C / SystemExit (2026-11-12:
        # phone at 45 °C): close it on any exit
        atexit.register(ring.close)
    stuck = 0                  # hints in a row whose move scores no goal unit (reset on a new level)
    last_goal = None
    last_screen = None
    last_timed = None
    last_hidden = 0
    no_goal_said = False
    levels_won, seen_win, want_play = 0, False, False     # --auto-next
    waits = 0                  # diagnostic frames kept for unsettled boards / non-level screens
    settled = None             # the stable frame seen right after our own move: reused, not waited for again
    while True:
        try:
            t_wait = time.monotonic()
            frame, settled = (settled, None) if settled is not None else (wait_stable(cfg, state_of, strict=True, on_frame=on_frame), None)
            t_stable = time.monotonic()
            if frame is None:                      # still moving after the timeout
                frame = screenshot(cfg)
                if classify_screen(frame) == "game":
                    if last_screen != "moving":
                        say("Поле ще рухається — чекаю, рішення на рухомому полі не приймаю…")
                    last_screen = "moving"
                    # session 5 hang (portal level): the board never settled and nothing was kept to see
                    # why, so every timeout keeps a frame pair with its pixel diff and state check
                    if run and waits < 30:
                        waits += 1
                        nxt = screenshot(cfg)
                        say(f"  кадри wait_{waits:02d}_a/b: різниця {frame_diff(frame, nxt, cfg.board_roi):.2f}%, "
                            f"стан {'той самий' if state_of(frame) == state_of(nxt) else 'інший'}")
                        cv2.imwrite(str(run / f"wait_{waits:02d}_a.png"), frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                        cv2.imwrite(str(run / f"wait_{waits:02d}_b.png"), nxt, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                    continue
        except DeviceError as e:
            say(f"Зв'язок з телефоном втрачено ({e}) — перевірте кабель або розблокуйте екран, чекаю…")
            settled = None
            time.sleep(2.0)
            continue
        screen = classify_screen(frame)
        if screen != "game":
            if ring:
                ring.resume()                   # between levels: the flow wave comes at the level start
            # never swipe on anything but a clean level screen; a dialog during a live run means
            # the level is over (lost) or needs a human decision, so the bot stops for good
            if screen == "popup" and not args.dry_run:
                raise SystemExit("Діалог поверх гри (рівень програно?) — зупиняюсь, нову спробу не починаю.")
            if args.auto_next and not (args.dry_run or args.confirm):
                h, w = frame.shape[:2]
                wb = win_button(frame)
                # the win screen must be seen on two frames in a row (a confetti frame mid-transition
                # is not enough); then «До головного меню», and «Грати» only after such a verified win
                if wb and seen_win:
                    seen_win = False
                    levels_won += 1
                    if levels_won > args.auto_next:
                        say(f"Рівень пройдено. Ліміт --auto-next {args.auto_next} вичерпано — зупиняюсь.")
                        return
                    say(f"Рівень пройдено ({levels_won}) — тисну «До головного меню».")
                    swipe(cfg, (round(wb[0] * w), round(wb[1] * h)), (round(wb[0] * w), round(wb[1] * h)))
                    want_play = True
                    time.sleep(2)
                    continue
                seen_win = bool(wb)
                pb = play_button(frame) if want_play else None
                if pb:
                    say("Меню — тисну «Грати» (наступний рівень).")
                    swipe(cfg, (round(pb[0] * w), round(pb[1] * h)), (round(pb[0] * w), round(pb[1] * h)))
                    want_play = False
                    time.sleep(3)
                    continue
            if screen != last_screen:
                if run and waits < 30:          # keep what the bot took for a non-level screen
                    waits += 1
                    cv2.imwrite(str(run / f"screen_{waits:02d}_{screen}.png"), frame,
                                [cv2.IMWRITE_PNG_COMPRESSION, 1])
                say({"obscured": "Щось перекриває шапку гри (сповіщення/бульбашка чату) — чекаю…",
                       "popup": "Діалог поверх гри — чекаю…",
                       "menu": "Головне меню — чекаю, поки відкриєш рівень…"}.get(screen, "Не екран рівня — чекаю…"))
            last_screen = screen
            time.sleep(1.5)
            continue
        last_screen = screen
        grid, state = recognise(frame)
        if grid is None:
            print("Поле не знайдено (меню/підказка/анімація) — чекаю…")
            time.sleep(1.5)
            continue
        seen_key = state.key()                  # the board as seen (before hidden jelly/ice is added)
        step += 1
        if run:
            save(run / f"{step:04d}.png", frame)
        timed = is_timed(frame)
        left = read_counter(frame, timed)
        sig = (grid.rows, grid.cols, tuple(map(tuple, grid.present)))
        if sig != level_sig or (left is not None and last_left is not None and left > last_left):
            level_sig, flow, flow_checks, stuck = sig, None, 0, 0           # a new level
            pending_ctx = None
            refused.clear()
        if ring and flow is None and flow_checks < 3 and not timed:
            ring.resume()                       # no-op unless the level changed without a menu between
            # the game shows the flow as a wave of growing cells at the level start (user): look for
            # it in the last seconds of the background stream
            ts, fs = ring.frames()
            if not ts or ts[-1] - ts[0] < 4.0:
                # the stream has just started (bot restarted mid-level): collect 4 s first; the wave
                # shows often enough to be caught then (2026-11-12, snake level: found within 3 s)
                time.sleep(max(0.0, 4.0 - (ts[-1] - ts[0] if ts else 0.0)))
                ts, fs = ring.frames()
            flow_checks += 1
            flow = detect_flow(fs, ts, scaled(grid, 0.25)) if len(fs) >= 10 else None
            if flow:
                say("Рівень з течією фішок (за хвилею підсвічування):\n" + describe_flow(flow, grid))
        if ring and ring.running and (flow is not None or flow_checks >= 3 or timed):
            ring.pause()                        # flow known: the stream only heats the phone now
        state, goal, hidden, timed, left, d, exclude = inputs(frame, state, flow)
        if pending_ctx is not None and sig == pending_ctx.level_sig:
            ep = verify_outcome(pending_ctx, state, goal, moves_left_after=left)
            learner.update_from_episode(ep)
            say(f"Перевірка ходу {pending_ctx.move.a}→{pending_ctx.move.b}: {ep.outcome} "
                f"({ep.outcome_reason}; точність поля {ep.cell_accuracy:.0%}, "
                f"прогрес {ep.actual_goal_progress}/{ep.expected_goal_progress})")
            pending_ctx = None
        if hidden and hidden != last_hidden:
            say(f"Лід під блоками: {hidden} (видимого менше, ніж на значку цілі) — враховую.")
        last_hidden = hidden
        goal_s = describe(goal) + (f"  (лишилось: {', '.join(f'{k} {v}' for k, v in goal.left.items())})"
                                   if goal.left else "") + (f"  (виконано: {', '.join(sorted(goal.done))})"
                                                            if goal.done else "")
        if goal_s != last_goal:
            last_goal = goal_s
            say(f"Ціль: {goal_s}")
        if not goal.known() and not (args.dry_run or args.confirm):
            # 2026-11-12: a goal of two small item cards was not recognised and the bot played 70 moves
            # blind (lost). Without a goal no move is made (user: "say so, don't play blind")
            if not no_goal_said:
                say("Не бачу ціль рівня — не ходжу. Зроби хід сам, або зупини мене й задай ціль --target.")
            no_goal_said = True
            time.sleep(2)
            continue
        no_goal_said = False
        if timed != last_timed:
            last_timed = timed
            say("Рівень на час (глибина %d)." % timed_depth if timed else "Рівень на ходи (глибина %d)." % depth)
        key = spec_key(seen_key, state, goal, timed, left, d, exclude)
        if spec["key"] == key:
            move = spec["fut"].result()         # searched on an identical frame while this one was taken
        else:
            move = search(state, goal, timed, left, d, exclude, img=frame, level_sig_=sig)
        spec["key"], spec["fut"] = None, None
        t_think = time.monotonic()
        writer.submit(lambda f=frame, g=grid, st=state, m=move: cv2.imwrite(str(debug / "latest.png"),
                                                                            draw(f, g, st, m)))
        if move is None:
            say("Ходів немає — чекаю…")
            if ring and flow is None:
                # no moves while the flow is unknown: the game shows the wave from time to time,
                # so look for it again (2026-11-14: a flow level started before the bot, no wave seen)
                flow_checks = 0
            time.sleep(2)
            continue
        ev = move.events
        last_left = left
        stuck = stuck + 1 if goal.known() and goal_units(move.events, goal) == 0 else 0
        if args.boosters and use_glove(
            args, cfg, frame, grid, state, goal, move, left, timed, state_of, say,
            stuck, cost_model=cost_model,
            weights=learner.active_weights(enable_structural=True) if learner.enabled else None
        ):
            stuck = -2      # the next "stuck" glove needs 5 fruitless hints, not 3
            pending_ctx = None
            continue
        pending_ctx = capture_move_context(
            state, goal, move, grid=grid, level_sig=sig, moves_left=left
        )
        left_s = "" if left is None else (f"  [лишилось {left} с]" if timed else f"  [лишилось ходів: {left}]")
        if move.wins:
            left_s += "  [цей хід завершує рівень]"
        if ev.combo_kind:
            left_s += f"  [комбо {ev.combo_kind}]"
        elif ev.max_cluster >= 4:
            left_s += f"  [кластер {ev.max_cluster}]"
        if move.samples:
            left_s += f"  [випадкових варіантів: {move.samples}]"
        say(f"Хід {moves_done + 1}: {move.a} → {move.b}  оцінка {move.score:.0f}{left_s} "
              f"(згорить {ev.cleared}, лід {ev.ice}, желе {ev.jelly}, удари по блоках {ev.hits})")

        if args.confirm:
            go = debug / "go"
            go.unlink(missing_ok=True)
            print("Підтверди хід: Enter (або файл debug/go), q — вийти; або походи сам на телефоні.", flush=True)
            answer = wait_confirm(go, lambda: state_of(screenshot(cfg)) != seen_key)
            if answer == "quit":
                print("Зупинено за командою.")
                return
            if answer == "player":
                say("Гравець походив сам (бот не свайпав).")
                pending_ctx = None
                continue
            say("Підтверджено — ходжу.")
        if args.dry_run:
            hinted = time.monotonic()
            changed = 0
            while changed < 2:     # wait for the player's move; one odd frame (a misread) is not a move
                changed = changed + 1 if state_of(screenshot(cfg)) != seen_key else 0
                if not changed:
                    time.sleep(0.3)
            now = time.monotonic()
            # player timing (user, 2026-11-12): detected within ~0.7 s (one screenshot + recognition)
            say(f"Гравець походив: {now - hinted:.1f} с після підказки"
                + (f", {now - last_player_move:.1f} с після попереднього ходу" if last_player_move else ""))
            last_player_move = now
            moves_done += 1
        else:
            # the board may have shifted while waiting for a confirmation: swipe only on the board hinted
            # (one odd frame is not a change: the game's idle-hint pulse can flip a cell for a frame)
            if args.confirm and not any(state_of(screenshot(cfg)) == seen_key for _ in range(4)):
                say("Поле змінилося, поки чекав підтвердження — хід не роблю, рахую заново.")
                pending_ctx = None
                continue
            pts = safe_swipe_points(grid.center(*move.a), grid.center(*move.b), frame.shape[1], grid.pitch)
            t_sw = time.monotonic()
            swipe(cfg, *pts)
            # timing of one move (user, 2026-11-12: "the bot sometimes waits very long")
            say(f"⏱ чекав стабільне поле {t_stable - t_wait:.1f} с, думав {t_think - t_stable:.1f} с, "
                f"жест {time.monotonic() - t_sw:.1f} с")
            time.sleep(0.5)
            settled = wait_stable(cfg, state_of, strict=True, on_frame=on_frame)
            if (settled is not None and state_of(settled) == seen_key and not timed and left is not None
                    and read_counter(settled, False) == left):
                # 2026-11-12: one live swipe got no reaction at all (no swap animation, counter kept):
                # the game never took it, so no move was spent — send it once more, slower
                say("Гра не прийняла свайп (поле й лічильник ходів ті самі) — повторюю.")
                swipe(cfg, *pts, mode="input")  # the proven gesture, whatever --swipe-mode says
                time.sleep(0.5)
                settled = wait_stable(cfg, state_of, strict=True, on_frame=on_frame)
            if settled is not None and state_of(settled) == seen_key and move.a == move.b:
                # 2026-11-13 (level 46): the game ignored a tap on a special twice; no move was spent.
                # Do not tap that cell again on this level — look for another move.
                refused.add((move.a, move.b))
                pending_ctx = None
                say(f"Гра не прийняла тап на {move.a} (двічі) — більше туди не тапаю на цьому рівні.")
                continue
            if settled is not None and state_of(settled) == seen_key:
                # The game spends a move even on a swap that matches nothing (user, 2026-11-11),
                # so an unchanged board means recognition or the simulator is wrong: stop at once.
                raise SystemExit("Поле не змінилося після ходу — хід витрачено даремно, отже розпізнавання "
                                 "або симулятор помиляються. Зупиняюсь. Глянь debug/latest.png.")
            moves_done += 1
        if args.max_moves and moves_done >= args.max_moves:
            print("Досягнуто ліміту ходів.")
            return


def wait_confirm(go_file, board_changed) -> str:
    """Wait for a confirmation: Enter on the console (if it is a terminal) or `go_file` appearing
    (written by whoever relays the user's "yes"). "q" quits. A board change twice in a row means the
    player moved by hand. Returns "go", "quit" or "player"."""
    tty = sys.stdin.isatty()
    changed = 0
    while True:
        if go_file.exists():
            text = go_file.read_text(encoding="utf-8").strip().lower()
            go_file.unlink(missing_ok=True)
            return "quit" if text.startswith("q") else "go"
        if tty and select.select([sys.stdin], [], [], 0.3)[0]:
            return "quit" if sys.stdin.readline().strip().lower().startswith("q") else "go"
        if not tty:
            time.sleep(0.3)
        changed = changed + 1 if board_changed() else 0
        if changed >= 2:
            return "player"


def use_glove(args, cfg, frame, grid, state, goal, move, left, timed, state_of, say=print, stuck=0,
              cost_model: BoosterCostModel | None = None, weights=None) -> bool:
    """Evaluate and optionally apply a glove booster using the 6-step cost/utility policy.

    Gloves are per-account and scarce — only used when regular moves cannot realistically win or
    break a prolonged deadlock, and when expected progress minus move & booster cost is positive.
    Returns True if a glove was used (or, in dry-run, suggested).
    """
    if left is None or left < 1 or move.wins:
        return False
    model = cost_model or BoosterCostModel(
        cost_jab=cfg.cost_jab,
        cost_hook=cfg.cost_hook,
        cost_uppercut=cfg.cost_uppercut,
        max_boosters_per_level=args.boost_max,
        endgame_moves=args.boost_moves,
        endgame_seconds=args.boost_seconds,
        stuck_threshold=args.boost_stuck,
        min_stuck_progress=args.boost_stuck_min,
    )
    in_endgame = left <= (model.endgame_seconds if timed else model.endgame_moves)
    is_stuck = (not timed) and model.stuck_threshold > 0 and stuck >= model.stuck_threshold
    if not (in_endgame or is_stuck):
        return False
    counts = read_counts(frame)
    decision = evaluate_booster_decision(
        state,
        goal,
        counts,
        regular_move=move,
        moves_left=left,
        timed=timed,
        stuck_count=stuck,
        cost_model=model,
        weights=weights,
    )
    if not decision.should_use or decision.glove is None or decision.cell is None:
        if decision.suppressed_unnecessary:
            say(f"Рукавицю збережено ({decision.reason}).")
        return False
    glove, cell = decision.glove, decision.cell
    say(f"Рукавиця: {NAMES[glove]} на {cell}  ({decision.reason}, корисність {decision.net_utility:+.0f}, "
        f"економія ходів ~{decision.moves_saved:.1f}; цього типу лишилось {counts[glove]})")
    return _apply_glove(args, cfg, frame, grid, state, glove, cell, counts, state_of)


def _apply_glove(args, cfg, frame, grid, state, glove, cell, counts, state_of) -> bool:
    cv2.imwrite(str(ROOT / "debug" / "latest.png"),
                draw_glove(frame, grid, state, glove, cell, button(frame.shape, glove)))
    if args.dry_run or args.confirm:     # gloves: only shown, the player taps them (no confirm step yet)
        seen = state_of(frame)           # as seen: `state` may carry hidden jelly/ice
        while state_of(screenshot(cfg)) == seen:
            time.sleep(0.3)
        return True
    swipe(cfg, button(frame.shape, glove), button(frame.shape, glove))     # tap the glove
    time.sleep(0.7)
    swipe(cfg, grid.center(*cell), grid.center(*cell))                      # tap the cell
    time.sleep(0.5)
    after = wait_stable(cfg, state_of, strict=True)
    # the level may have just been won (no buttons on that screen): complain only if the game screen
    # is still there and the plate shows the same number
    if after is not None and classify_screen(after) == "game" and read_counts(after).get(glove) == counts[glove]:
        raise SystemExit("Рукавицю не застосовано (лічильник не зменшився) — зупиняюсь. Глянь debug/latest.png.")
    return True


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nЗупинено.")
