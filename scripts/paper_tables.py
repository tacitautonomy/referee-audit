"""Paper tables engine: full-corpus (4,400 ep) recomputation of every scoped (T3) result.

Outputs (printed + CSVs in corpus_out/):
  A. VLM calibration deciles, full corpus  (upgrades L4 miscalibration to T2)
  B. Within-task AUROC medians per policy x suite  (upgrades the 0.95 claim to T2)
  C. Fixed-horizon early detection (first 15 windows, leak-free) per policy x suite (A7)
  D. Hybrid fusion, rank-normalized within (policy x suite); weight fit on
     openvla+spatial only, validated everywhere else  (upgrades L7 fusion to T2)
  E. Deployment metrics per policy x suite: recall@budgets, review%-for-100%-recall (L7 T2)

Run (box, referee-venv, no GPU, ~1 min):  python scripts/paper_tables.py
"""
import numpy as np
import pandas as pd
import yaml
from scipy import stats

from referee.schema import load_corpus, corpus_path

cfg = yaml.safe_load(open("configs/experiment.yaml"))
df = load_corpus(corpus_path(cfg["output_dir"], f"{cfg['run_name']}_rollouts"))
df = df[~df.excluded].copy()
df["lss"] = df.judge_scores.apply(lambda j: j.get("lss", {}).get("score", np.nan))
df["vlm"] = df.judge_scores.apply(lambda j: j.get("vlm", {}).get("score", np.nan))
df["curve"] = df.judge_scores.apply(lambda j: j.get("lss", {}).get("per_step") or [])
df["fail"] = ~df.success
df = df.dropna(subset=["lss", "vlm"])
OUT = "corpus_out"


def auroc(f, s):
    f, s = np.asarray(f, float), np.asarray(s, float)
    if len(f) < 3 or len(s) < 3:
        return np.nan
    u = stats.mannwhitneyu(f, s, alternative="greater").statistic
    return u / (len(f) * len(s))


print("=" * 70)
print("A. VLM CALIBRATION DECILES (full corpus)")
d = df.copy()
d["_bin"] = pd.qcut(d.vlm, q=10, duplicates="drop")
A = d.groupby("_bin", observed=True).agg(n=("fail", "size"), fail_rate=("fail", "mean")).reset_index()
print(A.round(3).to_string(index=False))
A.to_csv(f"{OUT}/tbl_vlm_calibration_full.csv", index=False)
mid = d[(d.vlm >= 0.73) & (d.vlm <= 0.94)]
print(f"  '0.73-0.94 confident-failure' band, full corpus: n={len(mid)}, "
      f"actual fail rate={mid.fail.mean():.3f}")

print("=" * 70)
print("B. WITHIN-TASK AUROC (median per policy x suite; cells need >=3 fail & >=3 succ)")
rows = []
for (pid, suite), g in df.groupby(["policy_id", "suite"]):
    per_task = []
    for tid, t in g.groupby("task_id"):
        a = auroc(t.loc[t.fail, "lss"], t.loc[~t.fail, "lss"])
        if a == a:
            per_task.append(a)
    rows.append({"policy": pid, "suite": suite, "n_tasks_scored": len(per_task),
                 "median_within_task": round(float(np.median(per_task)), 3) if per_task else np.nan})
B = pd.DataFrame(rows)
print(B.to_string(index=False))
B.to_csv(f"{OUT}/tbl_within_task_full.csv", index=False)

print("=" * 70)
print("C. FIXED-HORIZON EARLY DETECTION (first 15 windows ~= 3s; leak-free) per policy x suite")
N = 15
d15 = df[df.curve.apply(len) >= N].copy()
d15["early"] = d15.curve.apply(lambda c: -float(np.mean(c[:N])))
rows = []
for (pid, suite), g in d15.groupby(["policy_id", "suite"]):
    rows.append({"policy": pid, "suite": suite, "n_fail": int(g.fail.sum()),
                 "auroc_first15w": round(auroc(g.loc[g.fail, "early"], g.loc[~g.fail, "early"]), 3),
                 "excluded_short_eps": int((df.policy_id.eq(pid) & df.suite.eq(suite)).sum() - len(g))})
C = pd.DataFrame(rows)
print(C.to_string(index=False))
C.to_csv(f"{OUT}/tbl_early_fixed_horizon.csv", index=False)
print("  (excluded_short_eps>0 mostly = fast successes shorter than 15 windows -> "
      "survivor bias noted; report alongside)")

print("=" * 70)
print("D. HYBRID (rank-norm within policy x suite; w fit on openvla+spatial ONLY)")
for col in ("lss", "vlm"):
    df[f"{col}_r"] = df.groupby(["policy_id", "suite"])[col].rank(pct=True)
sel = df[(df.policy_id == "openvla_libero") & (df.suite == "libero_spatial")]
ws = np.linspace(0, 1, 101)
w = max(ws, key=lambda w_: auroc((w_ * sel.lss_r + (1 - w_) * sel.vlm_r)[sel.fail],
                                 (w_ * sel.lss_r + (1 - w_) * sel.vlm_r)[~sel.fail]))
df["hyb_avg"] = (df.lss_r + df.vlm_r) / 2
df["hyb_w"] = w * df.lss_r + (1 - w) * df.vlm_r
rows = []
for (pid, suite), g in df.groupby(["policy_id", "suite"]):
    rows.append({"policy": pid, "suite": suite, "n_fail": int(g.fail.sum()),
                 "lss": round(auroc(g.loc[g.fail, "lss_r"], g.loc[~g.fail, "lss_r"]), 3),
                 "vlm": round(auroc(g.loc[g.fail, "vlm_r"], g.loc[~g.fail, "vlm_r"]), 3),
                 "hyb_rankavg": round(auroc(g.loc[g.fail, "hyb_avg"], g.loc[~g.fail, "hyb_avg"]), 3),
                 f"hyb_w(w={w:.2f})": round(auroc(g.loc[g.fail, "hyb_w"], g.loc[~g.fail, "hyb_w"]), 3)})
D = pd.DataFrame(rows)
print(D.to_string(index=False))
D.to_csv(f"{OUT}/tbl_hybrid_full.csv", index=False)
print("  (openvla+spatial row = FIT cell; every other row = validation)")

print("=" * 70)
print("E. DEPLOYMENT METRICS per policy x suite (latent judge)")
rows = []
for (pid, suite), g in df.groupby(["policy_id", "suite"]):
    s, y = g.lss.to_numpy(float), g.fail.to_numpy(bool)
    n, nf = len(y), int(y.sum())
    if nf < 3 or nf == n:
        continue
    order = np.argsort(-s)
    ys = y[order]
    row = {"policy": pid, "suite": suite, "n": n, "n_fail": nf,
           "base_rate": round(nf / n, 3)}
    for b in (0.10, 0.20, 0.30):
        k = max(1, int(n * b))
        row[f"recall@{int(b*100)}%"] = round(ys[:k].sum() / nf, 3)
    row["review%_100%recall"] = round(100 * (int(np.where(ys)[0].max()) + 1) / n, 1)
    rows.append(row)
E = pd.DataFrame(rows)
print(E.to_string(index=False))
E.to_csv(f"{OUT}/tbl_deployment_full.csv", index=False)
print("\n[saved] 5 CSVs in corpus_out/ — these are the paper's tables, first draft")
