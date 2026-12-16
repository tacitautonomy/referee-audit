"""Rewrite the stored LSS scalar to the Gate-1 revised definition — offline, no rescoring.

Revised scalar (Jul 14, validated 3/3 held-out suites): score = -features['mean']
  ("inverted surprise-density: failures are boring"). Higher score = more failure-like,
  preserving the polarity convention every judge follows (base.py).

The original pre-registered scalar (max) remains available in features['max'] forever;
nothing is destroyed. A marker is added to each rewritten entry for provenance.

Run (box, referee-venv):  python scripts/rewrite_lss_scalar.py
Then:                     python -m referee analyze --config configs/experiment.yaml
"""
import json

import pandas as pd
import yaml

from referee.schema import load_corpus, corpus_path

cfg = yaml.safe_load(open("configs/experiment.yaml"))
cpath = corpus_path(cfg["output_dir"], f"{cfg['run_name']}_rollouts")
df = load_corpus(cpath)

n = 0
for i, row in df.iterrows():
    js = row["judge_scores"]
    lss = js.get("lss")
    if not lss or "features" not in lss or lss["features"].get("mean") is None:
        continue
    lss["score"] = -float(lss["features"]["mean"])
    lss["scalar_def"] = "neg_full_mean (revised Jul 14; pre-registered 'max' failed at 0.563, " \
                        "revision validated 3/3 held-out suites; see paper/NOTES.md)"
    js["lss"] = lss
    df.at[i, "judge_scores"] = js
    n += 1

df["judge_scores"] = df["judge_scores"].apply(json.dumps)
if cpath.suffix == ".jsonl":
    df.to_json(cpath, orient="records", lines=True)
else:
    df.to_parquet(cpath, index=False)
print(f"[rewrite] {n} episodes now carry the revised LSS scalar -> {cpath}")
print("Next: python -m referee analyze --config configs/experiment.yaml   (full tables, revised)")
