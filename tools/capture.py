"""Запис кадрів гри з телефона, поки ти граєш сам.

    python -m tools.capture                # лише «спокійні» кадри (поле не рухається)
    python -m tools.capture --all          # усі кадри, що змінюються (для вивчення падіння фігурок)

Зупинка — Ctrl+C. Кадри лягають у samples/<дата_час>/.
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime

import cv2

from bot.config import ROOT, load_config
from bot.device import DeviceError, frame_diff, screenshot


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true", help="зберігати й кадри під час анімацій")
    ap.add_argument("--every", type=float, default=10.0,
                    help="зберігати кадр щонайменше раз на N секунд, навіть якщо екран не завмирає")
    args = ap.parse_args()

    cfg = load_config()
    out = ROOT / "samples" / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    print(f"Запис у {out}. Грай, Ctrl+C — зупинити.")

    prev = last_saved = None
    last_time = 0.0
    n = 0
    try:
        while True:
            try:
                cur = screenshot(cfg)
            except DeviceError as e:
                print(f"  adb: {e}; повтор за 2 с")
                time.sleep(2)
                continue
            stable = prev is not None and frame_diff(prev, cur, cfg.board_roi) < cfg.stable_diff
            new = last_saved is None or frame_diff(last_saved, cur, cfg.board_roi) >= cfg.stable_diff
            overdue = time.monotonic() - last_time > args.every
            if new and (stable or args.all or overdue):
                n += 1
                name = f"{n:04d}_{'stable' if stable else 'moving'}.png"
                cv2.imwrite(str(out / name), cur)
                last_saved, last_time = cur, time.monotonic()
                print(f"  {name}")
            prev = cur
    except KeyboardInterrupt:
        print(f"\nЗбережено кадрів: {n} → {out}")


if __name__ == "__main__":
    main()
