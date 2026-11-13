"""Night helper: what is on the phone screen now, and (only with --tap) one tap on a red button.

    python -m tools.screen_tap status            # screen kind + debug/screen_now.png (marked)
    python -m tools.screen_tap retry [--tap]     # loss dialog: the red «Грати ще» button
    python -m tools.screen_tap play [--tap]      # main menu: the red «Грати · Рівень N» button

Without --tap nothing is touched: the screen is saved to debug/screen_now.png with the found
button framed in green, so a human or an agent can look at it first. With --tap the button is
tapped once, and only if the screen kind matches (popup for retry, menu for play).
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np

from bot.config import ROOT, load_config
from bot.device import screenshot, swipe
from bot.screen import classify_screen, play_button


def red_button(img: np.ndarray, y0: float = 0.35, y1: float = 0.97):
    """Largest solid red button (≥ 30 % of the width, 2-12 % of the height) between y0 and y1 →
    (x, y, w, h) in pixels, or None. The loss dialog's «Грати ще» is not full width, so the menu's
    full-width detector does not fit it."""
    h, w = img.shape[:2]
    px = img.astype(np.int16)
    red = ((px[..., 2] > 170) & (px[..., 1] < 110) & (px[..., 0] < 110)).astype(np.uint8)
    red[: int(y0 * h)] = 0
    red[int(y1 * h):] = 0
    n, _, stats, _ = cv2.connectedComponentsWithStats(red)
    best = None
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if bw >= 0.3 * w and 0.02 * h <= bh <= 0.12 * h and area >= 0.6 * bw * bh:
            if best is None or area > best[4]:
                best = (x, y, bw, bh, area)
    return None if best is None else best[:4]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["status", "retry", "play"])
    ap.add_argument("--tap", action="store_true", help="tap the button once (otherwise only look)")
    args = ap.parse_args()
    cfg = load_config()
    img = screenshot(cfg)
    kind = classify_screen(img)
    h, w = img.shape[:2]
    point = None
    if args.what == "play":
        pb = play_button(img)
        point = (round(pb[0] * w), round(pb[1] * h)) if pb else None
    elif args.what == "retry":
        box = red_button(img) if kind == "popup" else None
        if box:
            x, y, bw, bh = box
            point = (x + bw // 2, y + bh // 2)
            cv2.rectangle(img, (x, y), (x + bw, y + bh), (0, 200, 0), 6)
    if point:
        cv2.circle(img, point, 30, (0, 200, 0), 6)
    out = ROOT / "debug" / "screen_now.png"
    cv2.imwrite(str(out), cv2.resize(img, (w // 2, h // 2)))
    print(f"екран: {kind}; кнопка: {point}; картинка: {out}")
    if args.what == "status":
        return
    if point is None:
        raise SystemExit("кнопку не знайдено — нічого не натискаю")
    if args.tap:
        swipe(cfg, point, point)
        print(f"натиснуто {point}")


if __name__ == "__main__":
    main()
