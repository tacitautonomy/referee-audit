"""Deployment-facing metrics: recall@review-budget, %-reviewed-for-full-recall, PR-AUC.

Complements AUROC (comparable, threshold-free) with the numbers an operator actually asks:
  "If my team reviews the top K% of episodes by judge score, what share of failures do we catch?"
  "What % must we review to catch EVERY failure?"  <- the 'fool-proof' number.

Computed per suite for lss, vlm, and the parameter-free rank-average hybrid.
Run (box, referee-venv, no GPU):  python scripts/deployment_metrics.py
"""
import numpy as np
import pandas as pd
import yaml

from referee.schema import load_corpus, corpus_path

BUDGETS = (0.05, 0.10, 0.20, 0.30)

cfg = yaml.safe_load(open("configs/experiment.yaml"))
df = load_corpus(corpus_path(cfg["output_dir"], f"{cfg['run_name']}_rollouts"))
df = df[~df.excluded].copy()
df["lss"] = df.judge_scores.apply(lambda d: d.get("lss", {}).get("score", np.nan))
df["vlm"] = df.judge_scores.apply(lambda d: d.get("vlm", {}).get("score", np.nan))
df = df.dropna(subset=["lss", "vlm"])
for col in ("lss", "vlm"):
    df[f"{col}_rank"] = df.groupby("suite")[col].rank(pct=True)
df["hybrid"] = (df.lss_rank + df.vlm_rank) / 2
df["fail"] = ~df.success


def pr_auc(y, s):
    order = np.argsort(-s)
    y = y[order]
    tp = np.cumsum(y)
    precision = tp / (np.arange(len(y)) + 1)
    return float((precision * y).sum() / max(y.sum(), 1))   # AP formulation


rows = []
for suite, g in df.groupby("suite"):
    for judge in ("lss", "vlm", "hybrid"):
        s, y = g[judge].to_numpy(float), g["fail"].to_numpy(bool)
        order = np.argsort(-s)                                # most failure-like first
        y_sorted = y[order]
        n, n_fail = len(y), int(y.sum())
        row = {"suite": suite, "judge": judge, "n_fail": n_fail,
               "pr_auc": round(pr_auc(y.astype(int), s), 3),
               "base_rate": round(n_fail / n, 3)}
        for b in BUDGETS:
            k = max(1, int(n * b))
            row[f"recall@{int(b*100)}%"] = round(y_sorted[:k].sum() / max(n_fail, 1), 3)
        # smallest budget that catches EVERY failure:
        last_fail_pos = int(np.where(y_sorted)[0].max()) + 1 if n_fail else 0
        row["review%_for_100%recall"] = round(100 * last_fail_pos / n, 1)
        rows.append(row)

out = pd.DataFrame(rows)
print(out.to_string(index=False))
out.to_csv("corpus_out/deployment_metrics.csv", index=False)
print("\n[saved] corpus_out/deployment_metrics.csv")
print("Note: PR-AUC baseline = base_rate (random). review%_for_100%recall is the fool-proof number;")
print("compare against 100% (watch everything) — that delta is the product's labor savings.")
