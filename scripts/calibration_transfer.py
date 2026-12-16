"""A12: Does calibration TRANSFER to a novel policy family? Leave-one-policy-out (LOPO).

For each held-out policy: fit latent-score decile bins + their empirical failure rates on
the OTHER policies, then apply those FROZEN bins to the held-out policy and compare
predicted vs actual failure rate per bin. Also reports expected calibration error (ECE).

Also (A13): bootstrap 95% CIs for every regime-table cell (both judges), so small-n cells
wear their uncertainty. Offline, ~1 min. Outputs 2 CSVs.

Run (box, referee-venv):  python scripts/calibration_transfer.py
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
df["fail"] = ~df.success
df = df.dropna(subset=["lss", "vlm"])

print("== A12: LOPO calibration transfer (latent judge deciles) ==")
rows = []
POLICIES = [p for p in df.policy_id.unique() if p != "smolvla_base_zeroshot"]
for held in POLICIES:
    train, test = df[df.policy_id != held], df[df.policy_id == held]
    edges = np.quantile(train.lss, np.linspace(0, 1, 11))
    edges[0], edges[-1] = -np.inf, np.inf
    tr_bin = pd.cut(train.lss, edges, labels=False)
    predicted = train.groupby(tr_bin).fail.mean()          # failure rate per bin, fit set
    te_bin = pd.cut(test.lss, edges, labels=False)
    actual = test.groupby(te_bin).fail.agg(["mean", "size"])
    joined = actual.join(predicted.rename("predicted"), how="left").dropna()
    ece = float((joined["size"] / joined["size"].sum() * (joined["mean"] - joined.predicted).abs()).sum())
    mono = bool(joined["mean"].is_monotonic_increasing)
    rows.append({"held_out": held, "n_test": len(test), "bins_hit": len(joined),
                 "ECE": round(ece, 3), "monotone_on_heldout": mono,
                 "max_bin_gap": round(float((joined["mean"] - joined.predicted).abs().max()), 3)})
    detail = joined.reset_index().rename(columns={"mean": "actual_fail_rate", "size": "n"})
    detail.insert(0, "held_out", held)
    detail.to_csv(f"corpus_out/lopo_detail_{held}.csv", index=False)
L = pd.DataFrame(rows)
print(L.to_string(index=False))
L.to_csv("corpus_out/tbl_lopo_transfer.csv", index=False)
print("Reading: low ECE + monotone => thresholds transfer across policy families;")
print("high ECE but monotone => RANKING transfers, PROBABILITIES need per-policy recalibration")
print("(= the 'small labeled sample per new deployment' product claim, measured);")
print("non-monotone => calibration is policy-local, full stop. All three outcomes reportable.\n")

print("== A13: bootstrap 95% CIs per regime cell (both judges) ==")
rng = np.random.default_rng(0)
rows = []
for (pid, suite), g in df.groupby(["policy_id", "suite"]):
    f, s = g[g.fail], g[~g.fail]
    if len(f) < 3 or len(s) < 3:
        continue
    for judge in ("lss", "vlm"):
        fa, sa = f[judge].to_numpy(), s[judge].to_numpy()
        boots = []
        for _ in range(1000):
            fb = rng.choice(fa, len(fa)); sb = rng.choice(sa, len(sa))
            u = stats.mannwhitneyu(fb, sb, alternative="greater").statistic
            boots.append(u / (len(fb) * len(sb)))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        u = stats.mannwhitneyu(fa, sa, alternative="greater").statistic
        rows.append({"policy": pid, "suite": suite, "judge": judge, "n_fail": len(f),
                     "auroc": round(u / (len(fa) * len(sa)), 3),
                     "ci_lo": round(lo, 3), "ci_hi": round(hi, 3)})
C = pd.DataFrame(rows)
print(C.to_string(index=False))
C.to_csv("corpus_out/tbl_regime_cis.csv", index=False)
print("[saved] tbl_lopo_transfer.csv, lopo_detail_*.csv, tbl_regime_cis.csv")
