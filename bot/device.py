"""Шар пристрою: знімок екрана та свайпи через ADB."""
from __future__ import annotations

import subprocess
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from .config import Config


class DeviceError(RuntimeError):
    pass


def _adb(cfg: Config, *args: str, timeout: float = 15.0) -> bytes:
    cmd = ["adb"] + (["-s", cfg.serial] if cfg.serial else []) + list(args)
    try:
        res = subprocess.run(cmd, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        raise DeviceError(f"adb не відповів за {timeout} с: {' '.join(args)}") from e
    if res.returncode != 0:
        raise DeviceError(res.stderr.decode(errors="replace").strip() or "помилка adb")
    return res.stdout


def screenshot(cfg: Config) -> np.ndarray:
    """Current screen frame, BGR.

    Raw RGBA from `screencap`, gzip -1 on the phone: lossless and ~0.5 s per frame instead of
    ~0.8 s for `screencap -p` (PNG encoding on the phone is slow; raw 13 MB over USB 2.0 is slower)."""
    raw = _adb(cfg, "exec-out", "screencap | gzip -1")
    try:
        img = decode_raw(zlib.decompress(raw, 31))
    except (zlib.error, ValueError) as e:
        raise DeviceError(f"не вдалося декодувати знімок екрана (пристрій заблоковано?): {e}") from e
    return img


def decode_raw(data: bytes) -> np.ndarray:
    """`screencap` raw output → BGR. Header: width, height, format (1 = RGBA_8888) and, on newer
    Android, a colour-space word; its size is whatever precedes width*height*4 pixel bytes."""
    w, h, fmt = np.frombuffer(data[:12], "<u4")
    head = len(data) - int(w) * int(h) * 4
    if fmt != 1 or head not in (12, 16):
        raise ValueError(f"unexpected screencap header: {w}x{h} format {fmt}, header {head} B")
    rgba = np.frombuffer(data, np.uint8, offset=head).reshape(int(h), int(w), 4)
    return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)


def stream(cfg: Config, seconds: float = 4.0, size: tuple[int, int] = (610, 1356), every: int = 3) -> list[np.ndarray]:
    """A burst of fast frames: `adb exec-out screenrecord` as an H.264 stream decoded by ffmpeg
    (~60 fps at half size, starts in ~0.4 s, runs alongside the phone's own screenrecord loop).
    Keeps every `every`-th frame. Frames are only produced while the screen changes, so the frame
    index is a time proxy only during continuous animation (the flow wave)."""
    w, h = size
    adb = ["adb"] + (["-s", cfg.serial] if cfg.serial else []) + [
        "exec-out", "screenrecord", "--output-format=h264", "--time-limit", str(int(np.ceil(seconds))),
        "--size", f"{w}x{h}", "-"]
    src = subprocess.Popen(adb, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    dec = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-f", "h264", "-i", "-", "-f", "rawvideo",
                            "-pix_fmt", "bgr24", "-"], stdin=src.stdout, stdout=subprocess.PIPE)
    src.stdout.close()
    frames, n = [], 0
    try:
        while True:
            buf = dec.stdout.read(w * h * 3)
            if len(buf) < w * h * 3:
                break
            if n % every == 0:
                frames.append(np.frombuffer(buf, np.uint8).reshape(h, w, 3))
            n += 1
    finally:
        for p in (src, dec):
            try:
                p.wait(timeout=seconds + 5)
            except subprocess.TimeoutExpired:
                p.kill()
    return frames


class FrameRing:
    """The last `keep` seconds of the screen as small frames (quarter size), from an endless H.264
    stream (`adb exec-out screenrecord`, restarted every ~170 s), so a short animation that already
    ended (the flow wave at a level start) can still be examined. Runs in a thread; `frames(since)`
    returns (times, frames).

    The stream heats the phone (2026-11-12: 45 °C), so it runs only while needed: `resume()` between
    levels / at a level start, `pause()` once the flow of the level is known."""

    def __init__(self, cfg: Config, keep: float = 8.0, size: tuple[int, int] = (610, 1356),
                 small: tuple[int, int] = (305, 678), every: int = 2):
        import collections
        import threading
        self.cfg, self.keep, self.size, self.small, self.every = cfg, keep, size, small, every
        self.buf = collections.deque()
        self.lock = threading.Lock()
        self.stop = False
        self.active = threading.Event()
        self.active.set()
        self.procs: list = []
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        w, h = self.size
        while not self.stop:
            if not self.active.wait(0.5):
                continue
            adb = ["adb"] + (["-s", self.cfg.serial] if self.cfg.serial else []) + [
                "exec-out", "screenrecord", "--output-format=h264", "--time-limit", "170",
                "--size", f"{w}x{h}", "-"]
            src = subprocess.Popen(adb, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            dec = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-f", "h264", "-i", "-", "-f", "rawvideo",
                                    "-pix_fmt", "bgr24", "-"], stdin=src.stdout, stdout=subprocess.PIPE)
            src.stdout.close()
            self.procs = [src, dec]
            n = 0
            while not self.stop and self.active.is_set():
                buf = dec.stdout.read(w * h * 3)
                if len(buf) < w * h * 3:
                    break
                n += 1
                if n % self.every:
                    continue
                img = cv2.resize(np.frombuffer(buf, np.uint8).reshape(h, w, 3), self.small,
                                 interpolation=cv2.INTER_AREA)
                now = time.monotonic()
                with self.lock:
                    self.buf.append((now, img))
                    while self.buf and self.buf[0][0] < now - self.keep:
                        self.buf.popleft()
            for p in self.procs:
                p.kill()
            if not self.stop and self.active.is_set():
                time.sleep(1.0)

    def frames(self, since: float = 0.0) -> tuple[list[float], list[np.ndarray]]:
        with self.lock:
            items = [x for x in self.buf if x[0] >= since]
        return [t for t, _ in items], [f for _, f in items]

    def resume(self) -> None:
        if not self.active.is_set():
            with self.lock:
                self.buf.clear()             # frames from before the pause would fake a time span
            self.active.set()

    def pause(self) -> None:
        if self.active.is_set():
            self.active.clear()
            for p in self.procs:             # unblocks the reader; the phone's screenrecord ends
                p.kill()

    @property
    def running(self) -> bool:
        return self.active.is_set()

    def close(self) -> None:
        self.stop = True
        self.active.clear()
        for p in self.procs:
            p.kill()


class Shell:
    """One persistent `adb shell` for taps and swipes (as in the Subway Surfers bot): no new adb
    connection per action, ~0.1-0.2 s saved. Unlike there, every command is waited for (two swipes
    must never overlap; the glove button tap must finish before the cell tap): it is followed by
    `echo <marker> $?` and the reply is read back.

    A dead shell (cable, adb restart) is reopened. A command is sent again only if writing it failed,
    i.e. it never reached the phone; once written, a missing reply raises DeviceError instead, since
    a repeated swipe would swap the pieces back and cost two moves."""

    def __init__(self, argv: list[str]):
        self.argv = argv
        self.p = None
        self.lines = None
        self.n = 0

    def _open(self) -> None:
        import queue
        import threading
        self.p = subprocess.Popen(self.argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.lines = queue.Queue()
        out, q = self.p.stdout, self.lines

        def reader():
            for line in out:
                q.put(line)
            q.put(None)                                # the shell ended
        threading.Thread(target=reader, daemon=True).start()

    def run(self, cmd: str, timeout: float = 10.0) -> int:
        import queue
        for attempt in (0, 1):
            if self.p is None or self.p.poll() is not None:
                self._open()
            self.n += 1
            mark = f"__npbot{self.n}__"
            try:
                self.p.stdin.write(f"{cmd}; echo {mark} $?\n")
                self.p.stdin.flush()
            except (BrokenPipeError, OSError):
                self.close()                           # not delivered: safe to try once more
                if attempt:
                    raise DeviceError(f"adb shell недоступний: {cmd}")
                continue
            deadline = time.monotonic() + timeout
            while True:
                try:
                    line = self.lines.get(timeout=max(deadline - time.monotonic(), 0.01))
                except queue.Empty:
                    self.close()
                    raise DeviceError(f"телефон не відповів за {timeout} с: {cmd}")
                if line is None:
                    self.close()
                    raise DeviceError(f"adb shell обірвався під час команди: {cmd}")
                if line.startswith(mark):
                    return int(line.split()[1])
        raise DeviceError(f"adb shell недоступний: {cmd}")

    def close(self) -> None:
        if self.p is not None:
            try:
                self.p.kill()
            except OSError:
                pass
        self.p = None


_SHELLS: dict = {}


def _shell(cfg: Config) -> Shell:
    if cfg.serial not in _SHELLS:
        _SHELLS[cfg.serial] = Shell(["adb"] + (["-s", cfg.serial] if cfg.serial else []) + ["shell"])
    return _SHELLS[cfg.serial]


EDGE = 0.12      # share of the screen width kept clear of the system back gesture at each side


def safe_swipe_points(p1, p2, width: int, pitch: float):
    """The phone uses gesture navigation: a swipe that starts near the left/right screen edge may be
    taken as "Back" (the edge zone is ~72-96 px on the 1220 px Xiaomi; outer board cells sit at
    93-95 px). A swap is the same whichever cell the finger starts on, so start on the cell nearer
    the middle; if that is still near an edge (a vertical swap in an outer column), shift both
    points 0.3 pitch inwards (still inside the cells)."""
    if p1 == p2:
        return p1, p2
    margin = lambda p: min(p[0], width - p[0])
    if margin(p2) > margin(p1):
        p1, p2 = p2, p1
    if margin(p1) < EDGE * width:
        dx = int(0.3 * pitch) * (1 if p1[0] < width / 2 else -1)
        p1, p2 = (p1[0] + dx, p1[1]), (p2[0] + dx, p2[1])
    return p1, p2


def swipe_cmd(p1: tuple[int, int], p2: tuple[int, int]) -> str:
    """A finger-like swipe: press, hold 0.12 s, move in three steps, release. On 2026-11-12 the game
    ignored a plain `input swipe` twice in a row (no animation, no move spent; both times the game's
    own idle hint was pulsing), while this gesture for the same move was taken at once. Each `input`
    call takes ~0.1-0.2 s on the phone, so the whole gesture lasts about a second."""
    (x1, y1), (x2, y2) = p1, p2
    steps = [f"input motionevent MOVE {round(x1 + (x2 - x1) * k)} {round(y1 + (y2 - y1) * k)}"
             for k in (0.3, 0.6, 1.0)]
    return "; ".join([f"input motionevent DOWN {x1} {y1}", "sleep 0.12", *steps, "sleep 0.05",
                      f"input motionevent UP {x2} {y2}"])


def swipe(cfg: Config, p1: tuple[int, int], p2: tuple[int, int], ms: int = 0) -> None:
    if p1 == p2:                                       # tap (activates a special piece)
        cmd = f"input tap {p1[0]} {p1[1]}"
    elif ms:                                           # plain fast swipe (old way), kept for a retry
        cmd = f"input swipe {p1[0]} {p1[1]} {p2[0]} {p2[1]} {ms}"
    else:
        cmd = swipe_cmd(p1, p2)
    code = _shell(cfg).run(cmd)
    if code != 0:
        raise DeviceError(f"{cmd}: код {code}")


def frame_diff(a: np.ndarray, b: np.ndarray, roi=None) -> float:
    """Частка (%) помітно змінених пікселів між кадрами, лише в межах roi (частки екрана).

    Рахуємо саме частку, а не середню різницю: одна фігурка, що падає, — це мала площа,
    і в середньому по кадру вона губиться. Маскот і таймери поза roi не заважають.
    """
    if a.shape != b.shape:
        return 100.0
    if roi is not None:
        h, w = a.shape[:2]
        x0, y0, x1, y1 = int(roi[0] * w), int(roi[1] * h), int(roi[2] * w), int(roi[3] * h)
        a, b = a[y0:y1, x0:x1], b[y0:y1, x0:x1]
    d = cv2.absdiff(a, b).max(axis=2)
    return float((d > 40).mean()) * 100.0


def wait_stable(cfg: Config, state_of=None, strict: bool = False, on_frame=None) -> np.ndarray | None:
    """Takes frames until the board settles (animations and cascades finished).

    Stable = few changed pixels inside the board area AND (if `state_of` is given) the same
    recognised state on two consecutive frames: ice glints add pixel noise but do not change the
    recognised board, a cascade tail does. After `cfg.stable_timeout` returns the last frame, or
    None if `strict` — the live loop must never decide on a board that is still moving (first live
    dry run: a long special chain outlasted the timeout and a mid-explosion frame was used).

    The next screenshot is taken in the background while the current one is recognised (capture
    ~0.5 s, recognition ~0.15 s). Only frames started inside this call are used, so nothing taken
    before a swipe can leak in; the capture still in flight on return is discarded.

    `on_frame(img, diff)` is called for every recognised frame (diff to the previous one, 100 for
    the first): the caller may start thinking about that board while the next capture runs.
    """
    pool = ThreadPoolExecutor(1)
    pending = pool.submit(screenshot, cfg)

    def grab():
        nonlocal pending
        img = pending.result()
        pending = pool.submit(screenshot, cfg)
        return img

    try:
        deadline = time.monotonic() + cfg.stable_timeout
        prev = grab()
        prev_key = state_of(prev) if state_of else None
        if on_frame:
            on_frame(prev, 100.0)
        same = 0            # consecutive frame pairs with an identical recognised state
        while True:
            cur = grab()
            cur_key = state_of(cur) if state_of else None
            same = same + 1 if cur_key == prev_key else 0
            diff = frame_diff(prev, cur, cfg.board_roi)
            if on_frame:
                on_frame(cur, diff)
            # the game's own idle hint (pulsing pieces) and portal glow keep 1-1.7% of the board
            # changing forever; such a "noisy but still" board needs one more identical state
            if same and (diff < cfg.stable_diff
                         or (diff < cfg.stable_diff_noisy and same >= 2 and state_of)
                         or (diff < cfg.stable_diff_busy and same >= 3 and state_of)):
                return cur
            if time.monotonic() > deadline:
                return None if strict else cur
            prev, prev_key = cur, cur_key
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
