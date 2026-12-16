"""Generative Judge — the WorldEval paradigm, kept honest as our expensive baseline.

Pipeline: world model (DreamDojo 2B / open Cosmos) rolls the policy's ACTIONS forward from the
episode's first frames -> imagined video -> VLMJudge grades the imagination.

GATE 2 (Playbook, Jul 14-15): if this isn't producing scores by Jul 15 noon, cut it and compare
against the published correlations in WorldEval (arXiv 2505.19017) / RoboWorld (2607.01060),
disclosed transparently in the paper. Do NOT let this class eat the sprint.

Cost accounting matters more than usual here — this judge exists to be measured against.
"""
from __future__ import annotations

from referee.judges.base import Judge
from referee.schema import EpisodeRecord, JudgeScore


class GenerativeJudge(Judge):
    name = "generative"

    def load(self) -> None:
        # INTEGRATION (Day 5, gated): DreamDojo checkpoints + inference from
        # https://github.com/NVIDIA/DreamDojo — needs first-frame conditioning + action sequence input.
        raise NotImplementedError(
            "Gated behind Playbook Gate 2. Wire only after LSS + VLM judges are producing scores."
        )

    def score_episode(self, rec: EpisodeRecord) -> JudgeScore:
        raise NotImplementedError("See load().")
