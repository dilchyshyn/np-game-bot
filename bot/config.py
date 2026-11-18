"""Налаштування бота. Значення за замовчуванням можна перекрити у config.toml.

Пороги підібрані за кадрами з відео гри (888x1920). Області задані частками екрана,
тож на іншому телефоні їх, імовірно, доведеться трохи зсунути.
"""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Config:
    # --- ADB ---
    serial: str = ""              # серійник пристрою, якщо підключено кілька
    swipe_ms: int = 150
    # "input": `input motionevent` (one Java start per event, gesture ~0.6 s, proven live);
    # "sendevent": events written straight to the touchscreen node (~0.15-0.2 s; not tried live yet)
    swipe_mode: str = "input"
    # per-phone hue correction, piecewise linear [[phone_hue, reference_hue], ...] (OpenCV H 0..179),
    # applied to every screenshot. Redmi Note 8 (2026-11-14): blue pieces 103-107 vs 108-119 on the
    # reference phone -> [[95, 95], [104, 110], [125, 125]]. Empty = no change.
    hue_map: tuple = ()
    stable_diff: float = 1.5      # % змінених пікселів у зоні поля, нижче якого кадри «однакові»
    stable_diff_noisy: float = 2.5  # below this: still if the recognised state repeats on 3 frames
    # jelly-covered boards with portals (session 5 hang): a glare sweeps the jelly and portals glow,
    # 3-5 % of a still board keeps changing; below this a board is still if the recognised state
    # repeats on 4 frames (cascades change cells, so they never look like that for ~1.5 s)
    stable_diff_busy: float = 8.0
    stable_timeout: float = 8.0

    # --- пошук сітки ---
    # область екрана, де шукаємо поле: частки (x0, y0, x1, y1)
    board_roi: tuple[float, float, float, float] = (0.0, 0.27, 1.0, 0.865)
    s_min: int = 90               # мін. насиченість «кольорового» пікселя (HSV)
    v_min: int = 80               # мін. яскравість «кольорового» пікселя (HSV)
    bg_v_max: int = 75            # яскравість, нижче якої піксель вважається фоном
    min_px_frac: float = 0.045    # мін. сторона фігурки як частка ширини екрана
    min_cells: int = 6            # менше вузлів — це не ігрове поле

    # --- ціль рівня: панель «Цілі» ---
    goal_roi: tuple[float, float, float, float] = (0.04, 0.155, 0.29, 0.26)

    # --- пошук ходу ---
    depth: int = 3                # на скільки ходів уперед рахувати
    beam: int = 8                 # скільки найкращих ходів розгортати на кожному рівні
    mc_budget: float = 0.0        # seconds of Monte Carlo refills per decision (0 = plain search; bench: no gain)
    mc_top: int = 6               # candidates of the plain search re-scored by Monte Carlo

    # --- адаптивне навчання та вартість бустерів ---
    adaptive: bool = True         # вчитися на реальних наслідках ходів та враховувати структуру поля
    learning_rate: float = 0.03   # крок оновлення ваг
    cost_jab: float = 320.0       # вартість джебу (1 клітинка)
    cost_hook: float = 480.0      # вартість хука (рядок)
    cost_uppercut: float = 520.0  # вартість аперкоту (стовпчик)


def load_config(path: str | Path | None = None) -> Config:
    """config.toml, then config_<ANDROID_SERIAL>.toml (per-phone settings such as hue_map)."""
    cfg = Config()
    paths = [Path(path)] if path else [ROOT / "config.toml"]
    serial = os.environ.get("ANDROID_SERIAL", "")
    if not path and serial:
        paths.append(ROOT / f"config_{serial}.toml")
    for p in paths:
        _load(cfg, p)
    return cfg


def _load(cfg: Config, p: Path) -> None:
    if p.exists():
        data = tomllib.loads(p.read_text(encoding="utf-8"))
        known = {f.name for f in fields(Config)}
        for k, v in data.items():
            if k not in known:
                raise KeyError(f"Невідомий параметр у {p.name}: {k}")
            setattr(cfg, k, tuple(v) if isinstance(v, list) else v)
