"""The calibration-corpus row. This schema IS the company asset — treat changes like API breaks.

One EpisodeRecord = one evaluated attempt = one row. Judges append scores to the same row.
Rows accumulate into the calibration corpus: the mapping from judge scores to real outcomes.
"""
from __future__ import annotations

import dataclasses
import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from referee import PROTOCOL_VERSION, __version__


@dataclass
class JudgeScore:
    judge: str                      # "lss" | "vlm" | "generative"
    score: float                    # scalar; higher = more likely FAILURE (unified polarity, Protocol §4)
    features: dict[str, float] = field(default_factory=dict)   # e.g. LSS {mean, max, early_mean, ...}
    per_step: list[float] | None = None                        # surprise curve etc. (stored separately if large)
    cost_gpu_s: float = 0.0
    wall_s: float = 0.0
    judge_config_hash: str = ""     # so a score is never separated from the config that produced it


@dataclass
class EpisodeRecord:
    # identity
    episode_id: str
    policy_id: str
    checkpoint: str                 # exact HF id or file checksum (Protocol §2.7)
    env: str                        # "libero"
    suite: str
    task_id: int
    task_instruction: str
    seed: int

    # ground truth & trace
    success: bool | None            # None until env reports / human labels
    n_steps: int = 0
    fps: float = 20.0
    video_path: str = ""
    actions_path: str = ""
    failure_tag: str = ""           # Protocol §2.5 taxonomy: grasp|placement|navigation|stall|other|""
    excluded: bool = False
    exclusion_reason: str = ""      # Protocol §2.6: zero silent exclusions

    # judge scores (appended in the score phase)
    judge_scores: dict[str, dict[str, Any]] = field(default_factory=dict)

    # provenance
    protocol_version: str = PROTOCOL_VERSION
    harness_version: str = __version__
    created_unix: float = field(default_factory=time.time)

    @staticmethod
    def new(policy_id: str, checkpoint: str, env: str, suite: str, task_id: int,
            task_instruction: str, seed: int) -> "EpisodeRecord":
        return EpisodeRecord(
            episode_id=uuid.uuid4().hex[:12], policy_id=policy_id, checkpoint=checkpoint,
            env=env, suite=suite, task_id=task_id, task_instruction=task_instruction,
            seed=seed, success=None,
        )

    def attach(self, js: JudgeScore) -> None:
        self.judge_scores[js.judge] = dataclasses.asdict(js)


# ---------- corpus I/O (parquet preferred; JSONL fallback so the harness runs anywhere) ----------

def _has_parquet() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        try:
            import fastparquet  # noqa: F401
            return True
        except ImportError:
            return False


def save_corpus(records: list[EpisodeRecord], out_dir: str | Path, name: str = "corpus") -> Path:
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in records:
        d = dataclasses.asdict(r)
        d["judge_scores"] = json.dumps(d["judge_scores"])   # nested dict -> JSON column
        rows.append(d)
    if _has_parquet():
        path = out / f"{name}.parquet"
        pd.DataFrame(rows).to_parquet(path, index=False)
    else:
        path = out / f"{name}.jsonl"
        with open(path, "w") as f:
            for d in rows:
                f.write(json.dumps(d) + "\n")
    return path


def load_corpus(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix == ".jsonl":
        df = pd.read_json(path, lines=True)
    else:
        df = pd.read_parquet(path)
    df["judge_scores"] = df["judge_scores"].apply(json.loads)
    return df


def corpus_path(out_dir: str | Path, name: str) -> Path:
    """Resolve whichever format exists (parquet preferred)."""
    out = Path(out_dir)
    pq = out / f"{name}.parquet"
    return pq if pq.exists() else out / f"{name}.jsonl"
