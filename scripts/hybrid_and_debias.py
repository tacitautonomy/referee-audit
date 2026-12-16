"""Hybrid judge (LSS + VLM) and de-biasing tests for the asymmetry narrative.

Offline — runs on the scored corpus, no GPU. Three questions:
 1. HYBRID: does fusing LSS + VLM beat both? (a) rank-average, parameter-free;
    (b) single weight w tuned on libero_spatial, validated on held-out suites.
 2. LENGTH CONFOUND: is LSS's libero_10 weakness (0.787) a length artifact?
    Re-score libero_10 with density over only the FIRST ~220 steps (spatial's horizon).
 3. PER-TASK: LSS vs VLM AUROC within libero_10 (n=25/task — directional only).

Run:  python scripts/hybrid_and_debias.py
"""
import numpy as np
import pandas as pd
import yaml
from scipy import stats

from referee.schema import load_corpus, corpus_path

STRIDE, WINDOW, HORIZON = 4, 16, 8          # must match configs judges.lss
MATCH_STEPS = 220                            # spatial's cap
MATCH_WINDOWS = (MATCH_STEPS - WINDOW - HORIZON) // STRIDE

cfg = yaml.safe_load(open("configs/experiment.yaml"))
df = load_corpus(corpus_path(cfg["output_dir"], f"{cfg['run_name']}_rollouts"))
df = df[~df.excluded].copy()
df["lss"] = df.judge_scores.apply(lambda d: d.get("lss", {}).get("score", np.nan))
df["vlm"] = df.judge_scores.apply(lambda d: d.get("vlm", {}).get("score", np.nan))
df["curve"] = df.judge_scores.apply(lambda d: d.get("lss", {}).get("per_step") or [])
df = df.dropna(subset=["lss", "vlm"])
df["fail"] = ~df.success


def auroc(fail_scores, succ_scores):
    f, s = np.asarray(fail_scores, float), np.asarray(succ_scores, float)
    if len(f) < 3 or len(s) < 3:
        return np.nan
    u = stats.mannwhitneyu(f, s, alternative="greater").statistic
    return u / (len(f) * len(s))


def suite_auroc(d, col):
    return {suite: auroc(g.loc[g.fail, col], g.loc[~g.fail, col]) for suite, g in d.groupby("suite")}


# rank-normalize per suite (judges' scales aren't comparable across scenes)
for col in ("lss", "vlm"):
    df[f"{col}_rank"] = df.groupby("suite")[col].rank(pct=True)

# --- 1a. parameter-free rank-average ---
df["hybrid_rankavg"] = (df.lss_rank + df.vlm_rank) / 2

# --- 1b. single weight tuned on spatial, validated elsewhere ---
sel = df[df.suite == "libero_spatial"]
ws = np.linspace(0, 1, 101)
best_w = max(ws, key=lambda w: auroc(
    (w * sel.lss_rank + (1 - w) * sel.vlm_rank)[sel.fail],
    (w * sel.lss_rank + (1 - w) * sel.vlm_rank)[~sel.fail]))
df["hybrid_w"] = best_w * df.lss_rank + (1 - best_w) * df.vlm_rank

print("== AUROC per suite: parents vs hybrids ==")
out = pd.DataFrame({
    "lss": suite_auroc(df, "lss"),
    "vlm": suite_auroc(df, "vlm"),
    "hybrid_rankavg": suite_auroc(df, "hybrid_rankavg"),
    f"hybrid_w (w={best_w:.2f} on spatial; validate elsewhere)": suite_auroc(df, "hybrid_w"),
}).round(3)
print(out.to_string())

# --- 2. length-matched LSS on libero_10 ---
print("\n== Length confound test: libero_10 density over first ~220 steps ==")
ten = df[df.suite == "libero_10"].copy()
ten["lss_matched"] = ten.curve.apply(
    lambda c: -float(np.mean(c[:MATCH_WINDOWS])) if len(c) >= 5 else np.nan)
ten = ten.dropna(subset=["lss_matched"])
print(f"full-curve AUROC: {auroc(ten.loc[ten.fail, 'lss'], ten.loc[~ten.fail, 'lss']):.3f}   "
      f"first-{MATCH_STEPS}-steps AUROC: "
      f"{auroc(ten.loc[ten.fail, 'lss_matched'], ten.loc[~ten.fail, 'lss_matched']):.3f}")
print("(matched >> full => length dilution explains the gap; matched ~= full => something real about long-horizon content)")

# --- 3. per-task breakdown inside libero_10 (directional, n=25/task) ---
print("\n== libero_10 per-task AUROC (LSS vs VLM vs hybrid_rankavg) ==")
rows = []
for tid, g in df[df.suite == "libero_10"].groupby("task_id"):
    rows.append({"task": tid, "n_fail": int(g.fail.sum()),
                 "lss": auroc(g.loc[g.fail, "lss"], g.loc[~g.fail, "lss"]),
                 "vlm": auroc(g.loc[g.fail, "vlm"], g.loc[~g.fail, "vlm"]),
                 "hybrid": auroc(g.loc[g.fail, "hybrid_rankavg"], g.loc[~g.fail, "hybrid_rankavg"])})
print(pd.DataFrame(rows).round(3).to_string(index=False))
