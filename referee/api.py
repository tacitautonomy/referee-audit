"""Referee Gateway API — demo-grade skeleton (YC-week artifact, not the sprint's critical path).

Run:  pip install -e '.[api]'   then   uvicorn referee.api:app --port 8080
Demo: curl -F "video=@episode.mp4" -F "instruction=fold the towel" localhost:8080/v1/judge

Honest status: this wraps whatever judges are wired. Until judges/latent_surprise.py's
INTEGRATION seams are connected on the GPU box, /v1/judge returns 501 with instructions —
the API surface is real, the engine arrives with Gate 1.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

try:
    from fastapi import FastAPI, Form, HTTPException, UploadFile
except ImportError as e:  # pragma: no cover
    raise ImportError("API extra not installed. Run: pip install -e '.[api]'") from e

from referee import PROTOCOL_VERSION
from referee.schema import EpisodeRecord

app = FastAPI(title="Referee Gateway", version="0.0.1",
              description="Judgment infrastructure for robot policies. Protocol v" + PROTOCOL_VERSION)

_JUDGES: dict = {}          # lazy singletons
_CALIBRATION = None         # optional: set REFEREE_CORPUS env var to a corpus file to enable


def _get_judge(name: str):
    if name in _JUDGES:
        return _JUDGES[name]
    import yaml
    cfg = yaml.safe_load(open(Path(__file__).parents[1] / "configs" / "experiment.yaml"))
    if name == "lss":
        from referee.judges.latent_surprise import LatentSurpriseJudge as J
    elif name == "vlm":
        from referee.judges.vlm_judge import VLMJudge as J
    else:
        raise HTTPException(400, f"unknown judge '{name}' (lss|vlm)")
    judge = J(cfg["judges"][name])
    try:
        judge.load()
    except NotImplementedError as e:
        raise HTTPException(501, f"Judge '{name}' engine not wired yet: {e} "
                                 f"(see referee/judges/ INTEGRATION notes)") from e
    _JUDGES[name] = judge
    return judge


def _calibrate(judge: str, score: float) -> dict:
    """Translate raw score -> empirical failure probability using the calibration corpus, if present."""
    global _CALIBRATION
    import os
    if _CALIBRATION is None and os.environ.get("REFEREE_CORPUS"):
        from referee.analysis import calibration_table
        from referee.schema import load_corpus
        df = load_corpus(os.environ["REFEREE_CORPUS"])
        _CALIBRATION = {j: calibration_table(df, j) for j in ("lss", "vlm") if
                        df["judge_scores"].apply(lambda d: j in d).any()}
    if not _CALIBRATION or judge not in _CALIBRATION:
        return {"calibrated": False,
                "note": "no calibration corpus loaded (set REFEREE_CORPUS); returning raw score only"}
    tab = _CALIBRATION[judge]
    # nearest bin lookup
    mids = tab["_bin"].apply(lambda b: b.mid).to_numpy(dtype=float)
    row = tab.iloc[int(np.argmin(np.abs(mids - score)))]
    return {"calibrated": True, "p_failure": float(row["fail_rate"]),
            "bin_n": int(row["n"]), "protocol_version": PROTOCOL_VERSION}


@app.get("/health")
def health() -> dict:
    return {"ok": True, "protocol_version": PROTOCOL_VERSION}


@app.get("/v1/calibration")
def calibration(judge: str = "lss") -> list[dict]:
    res = _calibrate(judge, 0.5)
    if not res.get("calibrated"):
        raise HTTPException(404, res["note"])
    tab = _CALIBRATION[judge].copy()
    tab["_bin"] = tab["_bin"].astype(str)
    return tab.to_dict(orient="records")


@app.post("/v1/judge")
async def judge_episode(video: UploadFile, instruction: str = Form(...),
                        judge: str = Form("lss")) -> dict:
    """Black-box judgment: video in, verdict out. No policy weights, no env access (Protocol §6)."""
    j = _get_judge(judge)
    with tempfile.NamedTemporaryFile(suffix=Path(video.filename or "ep.mp4").suffix,
                                     delete=False) as f:
        f.write(await video.read())
        tmp = f.name
    rec = EpisodeRecord.new(policy_id="external-blackbox", checkpoint="unknown",
                            env="uncontrolled", suite="blackbox", task_id=-1,
                            task_instruction=instruction, seed=-1)
    rec.video_path = tmp
    js = j.score_episode(rec)
    Path(tmp).unlink(missing_ok=True)
    return {
        "judge": js.judge,
        "score": js.score,                      # polarity: higher = more likely failure
        "features": js.features,
        "surprise_curve": js.per_step,
        "cost_gpu_s": js.cost_gpu_s,
        "provenance": "UNCONTROLLED (Protocol §6: no success-rate estimates for third-party video)",
        **_calibrate(js.judge, js.score),
    }
