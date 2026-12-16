"""Failure-phenotype breakdown: does an EVENTFUL-failure subpopulation exist, and how
badly does the revised (inverted surprise-density) scalar misrank it?

Motivated by the catastrophic-failure critique (Jul 14): under "failures are boring,"
a violent failure (collision, spill, dropped object) is eventful -> scored success-like.
This measures that blind spot instead of hand-waving it.

Definitions:
  eventfulness(episode) = raw full-curve mean surprise (UNinverted).
  eventful failure      = failure whose eventfulness exceeds the median eventfulness of
                          SUCCESSES on the same task (task-level; suite fallback if <3
                          successes on that task).

Outputs: per-suite table, AUROC split (boring-only vs eventful-only failures), and the
top-8 most eventful failures with video paths for human eyeballing.

Run (box, referee-venv, no GPU):  python scripts/phenotype_breakdown.py
"""
import numpy as np
import pandas as pd
import yaml
from scipy import stats

from referee.schema import load_corpus, corpus_path

cfg = yaml.safe_load(open("configs/experiment.yaml"))
df = load_corpus(corpus_path(cfg["output_dir"], f"{cfg['run_name']}_rollouts"))
df = df[~df.excluded].copy()
df["eventfulness"] = df["judge_scores"].apply(
    lambda d: d.get("lss", {}).get("features", {}).get("mean", np.nan))
df = df.dropna(subset=["eventfulness"])
df["score_inv"] = -df["eventfulness"]          # the revised scalar: higher = more failure-like


def auroc(fail, succ):
    fail, succ = np.asarray(fail, float), np.asarray(succ, float)
    if len(fail) < 3 or len(succ) < 3:
        return np.nan
    u = stats.mannwhitneyu(fail, succ, alternative="greater").statistic
    return u / (len(fail) * len(succ))


# --- tag eventful failures (task-level success median, suite fallback) ---
def success_median(row):
    g = df[(df.suite == row.suite) & (df.task_id == row.task_id) & (df.success)]
    if len(g) >= 3:
        return g["eventfulness"].median()
    return df[(df.suite == row.suite) & (df.success)]["eventfulness"].median()


fails = df[~df.success].copy()
fails["succ_median"] = fails.apply(success_median, axis=1)
fails["eventful"] = fails["eventfulness"] > fails["succ_median"]

print("== Failure phenotype breakdown (per suite) ==")
rows = []
for suite, g in df.groupby("suite"):
    f, s = g[~g.success], g[g.success]
    fe = fails[(fails.suite == suite) & (fails.eventful)]
    fb = fails[(fails.suite == suite) & (~fails.eventful)]
    # How success-like do eventful failures SCORE? percentile of each among successes
    # (100 = scored more failure-like than every success; 0 = more success-like than all).
    pct = [100.0 * (s["score_inv"] < v).mean() for v in fe["score_inv"]]
    rows.append({
        "suite": suite, "n_fail": len(f),
        "n_eventful": len(fe), "pct_eventful": round(100 * len(fe) / max(len(f), 1), 1),
        "auroc_all": round(auroc(f["score_inv"], s["score_inv"]), 3),
        "auroc_boring_only": round(auroc(fb["score_inv"], s["score_inv"]), 3),
        "auroc_eventful_only": round(auroc(fe["score_inv"], s["score_inv"]), 3),
        "eventful_med_succ_pctile": round(float(np.median(pct)), 1) if pct else np.nan,
    })
T = pd.DataFrame(rows)
print(T.to_string(index=False))
print("""
Reading guide:
  pct_eventful           share of failures that are MORE eventful than typical success.
  auroc_eventful_only    how the revised scalar handles them alone. <0.5 = actively misranked
                         (scored MORE success-like than real successes) — the blind spot, quantified.
  eventful_med_succ_pctile  median eventful-failure rank among successes (0 = worst case).
""")

top = fails.nlargest(8, "eventfulness")[
    ["episode_id", "suite", "task_id", "task_instruction", "eventfulness", "n_steps", "video_path"]]
print("== Top-8 most eventful FAILURES — watch these videos and label what you see ==")
print(top.to_string(index=False))
out = "corpus_out/phenotype_breakdown.csv"
T.to_csv(out, index=False)
print(f"\n[saved] {out}")
