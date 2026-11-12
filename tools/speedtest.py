"""Phone timing check — sends NO touch events, safe while a level is open.

    python -m tools.speedtest

Measures what one bot move is made of: a screenshot as the bot takes it, the phone-side parts of
it (capture alone, capture + gzip, compressed size), the start-up cost of one `input` call (the
current gesture runs five) and of one `sendevent` call (the --fast-swipe gesture runs ~25), and
whether the touchscreen node is writable for --fast-swipe.
"""
from __future__ import annotations

import time

from bot.config import load_config
from bot.device import DeviceError, _adb, screenshot, touch


def phone_ms(cfg, cmd: str, n: int = 3) -> float:
    """Median time of `cmd` measured on the phone itself (no adb round trip), ms."""
    out = [float(_adb(cfg, "shell", f"s=$(date +%s%N); {cmd} >/dev/null 2>&1; e=$(date +%s%N); "
                                    f"echo $(( (e - s) / 1000000 ))").decode().split()[-1]) for _ in range(n)]
    return sorted(out)[len(out) // 2]


def main() -> None:
    cfg = load_config()
    t = []
    for _ in range(5):
        t0 = time.monotonic()
        img = screenshot(cfg)
        t.append(time.monotonic() - t0)
    print(f"знімок як у бота: {1000 * sorted(t)[2]:.0f} мс (медіана з 5), {img.shape[1]}x{img.shape[0]}")
    print(f"  на телефоні: screencap {phone_ms(cfg, 'screencap'):.0f} мс, "
          f"screencap|gzip -1 {phone_ms(cfg, 'screencap | gzip -1'):.0f} мс, "
          f"стиснуто {int(_adb(cfg, 'shell', 'screencap | gzip -1 | wc -c').decode()) / 1e6:.1f} МБ")
    print(f"один запуск input (без дії): {phone_ms(cfg, 'input'):.0f} мс  (жест зараз: 5 запусків)")
    print(f"один запуск sendevent (без дії): {phone_ms(cfg, 'sendevent', 5):.0f} мс  (швидкий жест: ~25)")
    try:
        tc = touch(cfg)
        print(f"сенсор: {tc.dev}, діапазон {tc.max_x}x{tc.max_y}, екран {tc.width}x{tc.height}, "
              f"тиск {'є' if tc.pressure else 'нема'} — запис дозволено, --fast-swipe можливий")
    except DeviceError as e:
        print(f"--fast-swipe неможливий: {e}")


if __name__ == "__main__":
    main()
