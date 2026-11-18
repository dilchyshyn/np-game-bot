"""Persistent experience database for storing and retrieving Match-3 episodes, level profiles,
and learned strategy parameters across sessions.

Features:
  - Stores recorded move episodes (state fingerprint, move, predicted vs actual outcome,
    verdict, level signature) in an append-only JSONL database (`data/experience_db.jsonl`).
  - Stores versioned learned `WeightVector` snapshots and per-level-type performance statistics
    in `data/experience_weights.json`, with backup/restore support.
  - Identifies recurring board situations via structural feature fingerprints and retrieves
    similar historical states to adjust strategy or replay past scenarios.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from .config import ROOT
from .score import DEFAULT_WEIGHTS, WeightVector, analyze_structure

if TYPE_CHECKING:
    from .solver import Goal, State

DEFAULT_DB_PATH = ROOT / "data" / "experience_db.jsonl"
DEFAULT_WEIGHTS_PATH = ROOT / "data" / "experience_weights.json"


def level_signature(s: "State", goal: "Goal | None" = None) -> str:
    """Stable identifier for a level's board shape, portals/walls, and goal types."""
    shape_bits = "".join("1" if v is not None else "0" for row in s.t for v in row)
    g_names = ",".join(goal.names()) if goal is not None else "unknown"
    raw = f"{s.R}x{s.C}:{shape_bits}:w{len(s.walls)}:p{len(s.portals)}:f{bool(s.flow)}:{g_names}"
    h = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]
    return f"{s.R}x{s.C}_{g_names or 'none'}_{h}"


def state_feature_vector(s: "State", goal: "Goal | None" = None,
                         moves_left: int | None = None) -> list[float]:
    """Compact normalized numerical feature vector describing a board state for similarity lookup."""
    st = analyze_structure(s, goal)
    total_cells = max(sum(1 for row in s.t for v in row if v is not None), 1)
    rem_goal = sum(goal.left.values()) if (goal and goal.left) else 0
    return [
        round(st.movable_cells / total_cells, 4),
        round(st.special_count / 10.0, 4),
        round(st.adjacent_special_pairs / 5.0, 4),
        round(st.blocker_count / total_cells, 4),
        round(st.cage_count / total_cells, 4),
        round(st.ice_units / (2.0 * total_cells), 4),
        round(st.uncovered_jelly / total_cells, 4),
        round(st.accessible_targets / total_cells, 4),
        round(min(rem_goal, 100) / 100.0, 4),
        round(min(moves_left if moves_left is not None else 25, 40) / 40.0, 4),
    ]


def state_situation_hash(s: "State", goal: "Goal | None" = None,
                         moves_left: int | None = None) -> str:
    """Coarse bucket hash for identifying recurring board situations."""
    fv = state_feature_vector(s, goal, moves_left)
    buckets = [int(round(v * 5)) for v in fv]
    g_kind = ",".join(goal.names()) if goal else "none"
    return f"{g_kind}|" + ":".join(map(str, buckets))


@dataclass
class EpisodeRecord:
    """A single recorded move transition and its verified outcome."""
    timestamp: float
    level_sig: str
    situation_hash: str
    features: list[float]
    move_a: tuple[int, int]
    move_b: tuple[int, int]
    moves_left: int | None
    goal_names: list[str]
    goal_left_before: dict[str, int]
    goal_left_after: dict[str, int]
    predicted_score: float
    predicted_goal_units: int
    predicted_cleared: int
    predicted_ice: int
    predicted_jelly: int
    predicted_hits: int
    predicted_created: float
    actual_goal_units: int
    actual_cell_match_rate: float
    structural_delta_access: int
    structural_delta_specials: int
    structural_delta_mobility: int
    verdict: str                  # "successful", "neutral", or "unsuccessful"
    reward_signal: float          # normalized advantage / surprise signal
    discrepancy_notes: list[str] = field(default_factory=list)
    used_booster: str | None = None
    predicted_max_cluster: int = 0
    combo_kind: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        d["move_a"] = list(self.move_a)
        d["move_b"] = list(self.move_b)
        return d

    @property
    def outcome(self) -> str:
        return self.verdict

    @property
    def outcome_reason(self) -> str:
        return ", ".join(self.discrepancy_notes) if self.discrepancy_notes else self.verdict

    @property
    def cell_accuracy(self) -> float:
        return self.actual_cell_match_rate

    @property
    def expected_goal_progress(self) -> int:
        return self.predicted_goal_units

    @property
    def actual_goal_progress(self) -> int:
        return self.actual_goal_units

    @property
    def goal_error(self) -> int:
        return self.actual_goal_units - self.predicted_goal_units

    @property
    def specials_gained(self) -> int:
        return self.structural_delta_specials

    @property
    def state_features(self) -> list[float]:
        return self.features

    @classmethod
    def from_dict(cls, d: dict) -> "EpisodeRecord":
        data = dict(d)
        data["move_a"] = tuple(data["move_a"])
        data["move_b"] = tuple(data["move_b"])
        return cls(**data)


class ExperienceStore:
    """Persistent storage and retrieval of move experiences and adaptive weights."""

    def __init__(self, db_path: Path | str | None = None,
                 weights_path: Path | str | None = None):
        if db_path is None:
            self.db_path = DEFAULT_DB_PATH
            self.weights_path = Path(weights_path) if weights_path is not None else DEFAULT_WEIGHTS_PATH
        else:
            p = Path(db_path)
            if p.suffix not in (".jsonl", ".json"):
                self.db_path = p / "experience_db.jsonl"
                self.weights_path = Path(weights_path) if weights_path is not None else (p / "experience_weights.json")
            else:
                self.db_path = p
                self.weights_path = Path(weights_path) if weights_path is not None else p.with_name("experience_weights.json")
        self.episodes: list[EpisodeRecord] = []
        self.by_situation: dict[str, list[EpisodeRecord]] = {}
        self.by_level: dict[str, list[EpisodeRecord]] = {}
        self.weights: WeightVector = DEFAULT_WEIGHTS.copy()
        self.weight_history: list[dict] = []
        self._load()

    def load_weights(self) -> WeightVector:
        return self.weights.copy()

    def _load(self) -> None:
        if self.weights_path.exists():
            try:
                payload = json.loads(self.weights_path.read_text(encoding="utf-8"))
                if "weights" in payload:
                    self.weights = WeightVector.from_dict(payload["weights"]).clamp()
                self.weight_history = payload.get("history", [])
            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                self.weights = DEFAULT_WEIGHTS.copy()

        if self.db_path.exists():
            try:
                with open(self.db_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        rec = EpisodeRecord.from_dict(json.loads(line))
                        self._index(rec)
            except (OSError, json.JSONDecodeError, TypeError, KeyError):
                pass

    def _index(self, rec: EpisodeRecord) -> None:
        self.episodes.append(rec)
        self.by_situation.setdefault(rec.situation_hash, []).append(rec)
        self.by_level.setdefault(rec.level_sig, []).append(rec)

    def record_episode(self, rec: EpisodeRecord, persist: bool = True) -> None:
        self._index(rec)
        if persist:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.db_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")

    def save_weights(self, weights: WeightVector, note: str = "") -> None:
        """Saves current weights and appends previous snapshot to history for reproducibility/rollback."""
        self.weights = weights.copy().clamp()
        self.weight_history.append({
            "timestamp": time.time(),
            "note": note,
            "weights": self.weights.to_dict(),
        })
        if len(self.weight_history) > 50:
            self.weight_history = self.weight_history[-50:]
        self.weights_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "updated_at": time.time(),
            "weights": self.weights.to_dict(),
            "history": self.weight_history,
        }
        tmp = self.weights_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.weights_path)

    def restore_weights(self, step_index: int = -2) -> WeightVector:
        """Restores weights from a historical checkpoint (`0` = baseline weights, `-2` = previous
        saved state, or `step_index` in `weight_history`)."""
        if step_index == 0 or not self.weight_history:
            self.weights = DEFAULT_WEIGHTS.copy()
            self.save_weights(self.weights, note="reset_baseline")
            return self.weights
        try:
            entry = self.weight_history[step_index]
            self.weights = WeightVector.from_dict(entry["weights"]).clamp()
        except (IndexError, KeyError):
            self.weights = DEFAULT_WEIGHTS.copy()
        self.save_weights(self.weights, note="restored_checkpoint")
        return self.weights

    def query_similar(self, s: "State", goal: "Goal | None" = None,
                      moves_left: int | None = None, top_k: int = 5,
                      max_dist: float = 0.35) -> list[EpisodeRecord]:
        """Finds historical episodes from identical situation buckets or close Euclidean feature distance."""
        sh = state_situation_hash(s, goal, moves_left)
        exact = self.by_situation.get(sh, [])
        if len(exact) >= top_k:
            return exact[-top_k:]

        fv = state_feature_vector(s, goal, moves_left)
        g_names = set(goal.names()) if goal else set()
        scored = []
        for ep in self.episodes:
            if g_names and set(ep.goal_names) != g_names:
                continue
            if len(ep.features) != len(fv):
                continue
            dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(fv, ep.features)))
            if dist <= max_dist:
                scored.append((dist, ep))
        scored.sort(key=lambda x: x[0])
        return [ep for _, ep in scored[:top_k]]

    def summary_stats(self) -> dict:
        """Returns aggregate statistics across all stored episodes."""
        total = len(self.episodes)
        if total == 0:
            return {
                "total_episodes": 0,
                "successful": 0,
                "neutral": 0,
                "unsuccessful": 0,
                "outcomes": {"successful": 0, "neutral": 0, "unsuccessful": 0},
                "mean_cell_match_rate": 1.0,
                "mean_goal_error": 0.0,
                "unique_situations": 0,
                "unique_levels": 0,
            }
        succ = sum(1 for e in self.episodes if e.verdict == "successful")
        neut = sum(1 for e in self.episodes if e.verdict == "neutral")
        unsucc = sum(1 for e in self.episodes if e.verdict == "unsuccessful")
        match_rate = sum(e.actual_cell_match_rate for e in self.episodes) / total
        goal_err = sum(abs(e.predicted_goal_units - e.actual_goal_units) for e in self.episodes) / total
        return {
            "total_episodes": total,
            "successful": succ,
            "neutral": neut,
            "unsuccessful": unsucc,
            "outcomes": {"successful": succ, "neutral": neut, "unsuccessful": unsucc},
            "mean_cell_match_rate": round(match_rate, 4),
            "mean_goal_error": round(goal_err, 4),
            "unique_situations": len(self.by_situation),
            "unique_levels": len(self.by_level),
        }
