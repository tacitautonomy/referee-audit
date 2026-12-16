"""Judge interface. A judge never sees ground truth at scoring time (Protocol §1).

Unified polarity across all judges: HIGHER score = MORE LIKELY FAILURE.
(VLM 'success confidence' is therefore inverted at the adapter boundary — one convention, zero bugs.)
"""
from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from typing import Any

import imageio.v2 as imageio
import numpy as np

from referee.schema import EpisodeRecord, JudgeScore


def load_video_frames(path: str, every_n: int = 1, max_frames: int | None = None) -> np.ndarray:
    reader = imageio.get_reader(path)
    frames = []
    for i, f in enumerate(reader):
        if i % every_n == 0:
            frames.append(f)
        if max_frames and len(frames) >= max_frames:
            break
    reader.close()
    return np.stack(frames)  # T x H x W x 3 uint8


class Judge(ABC):
    name: str = "base"

    def __init__(self, config: dict[str, Any], device: str = "cuda"):
        self.config = config
        self.device = device
        self.config_hash = hashlib.sha256(
            json.dumps(config, sort_keys=True).encode()
        ).hexdigest()[:12]

    @abstractmethod
    def load(self) -> None: ...

    @abstractmethod
    def score_episode(self, rec: EpisodeRecord) -> JudgeScore:
        """Consumes rec.video_path (+ rec.actions_path if action-conditioned). Never rec.success."""

    def _finalize(self, score: float, features: dict[str, float],
                  per_step: list[float] | None, gpu_s: float, wall_s: float) -> JudgeScore:
        return JudgeScore(judge=self.name, score=float(score), features=features,
                          per_step=per_step, cost_gpu_s=gpu_s, wall_s=wall_s,
                          judge_config_hash=self.config_hash)
