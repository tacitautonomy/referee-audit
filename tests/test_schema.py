"""Smoke tests that run WITHOUT GPU or heavy deps: schema round-trip + analysis math on synthetic data.
Run: pytest tests/ -q
"""
import numpy as np
import pandas as pd

from referee.schema import EpisodeRecord, JudgeScore, save_corpus, load_corpus
from referee import analysis


def _fake_records(n=200, seed=0):
    rng = np.random.default_rng(seed)
    recs = []
    for i in range(n):
        r = EpisodeRecord.new("polA" if i % 2 else "polB", "ckpt", "libero",
                              "libero_spatial", task_id=i % 5,
                              task_instruction="put the bowl in the microwave", seed=i)
        r.success = bool(rng.random() < (0.7 if r.policy_id == "polA" else 0.45))
        r.n_steps = 100
        # synthetic LSS: failures score higher on average -> AUROC must exceed 0.5
        base = 0.3 if r.success else 0.6
        curve = (base + 0.1 * rng.standard_normal(20)).clip(0, 1)
        r.attach(JudgeScore(judge="lss", score=float(curve.max()),
                            features={"mean": float(curve.mean())},
                            per_step=curve.tolist(), cost_gpu_s=0.5))
        recs.append(r)
    return recs


def test_roundtrip(tmp_path):
    recs = _fake_records()
    path = save_corpus(recs, tmp_path)
    df = load_corpus(path)
    assert len(df) == len(recs)
    assert isinstance(df.iloc[0]["judge_scores"], dict)
    assert "lss" in df.iloc[0]["judge_scores"]


def test_auroc_detects_signal(tmp_path):
    df = load_corpus(save_corpus(_fake_records(), tmp_path))
    a = analysis.auroc(df, "lss")
    assert a.iloc[0]["auroc"] > 0.75


def test_ranking_and_calibration(tmp_path):
    df = load_corpus(save_corpus(_fake_records(400), tmp_path))
    rank = analysis.policy_ranking(df, "lss")
    assert not rank.empty
    cal = analysis.calibration_table(df, "lss", bins=5)
    assert cal["fail_rate"].iloc[-1] >= cal["fail_rate"].iloc[0]  # higher score -> higher failure


def test_cost_ledger(tmp_path):
    df = load_corpus(save_corpus(_fake_records(), tmp_path))
    ledger = analysis.cost_ledger(df, gpu_dollar_per_hour=2.2)
    assert (ledger["usd_per_1k"] > 0).all()
