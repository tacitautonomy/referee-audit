"""Analysis: everything the paper's results section and the leaderboard need.

All functions consume the corpus DataFrame (schema.load_corpus). Pure numpy/scipy/pandas —
this module runs anywhere, no GPU, which means results are re-checkable by anyone. By design.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


# ---------- helpers ----------

def _judge_scores(df: pd.DataFrame, judge: str) -> pd.Series:
    return df["judge_scores"].apply(lambda d: d.get(judge, {}).get("score", np.nan))


def _valid(df: pd.DataFrame, judge: str) -> pd.DataFrame:
    out = df[~df["excluded"]].copy()
    out["_score"] = _judge_scores(out, judge)
    return out.dropna(subset=["_score", "success"])


# ---------- claim 1: failure prediction ----------

def auroc(df: pd.DataFrame, judge: str, by: str | None = None) -> pd.DataFrame:
    """AUROC of judge score for predicting FAILURE (score polarity: higher = failure).
    Equivalent to Mann-Whitney U. Bootstrap CI per Protocol §2.3."""
    d = _valid(df, judge)

    def _one(g: pd.DataFrame) -> pd.Series:
        fail = g.loc[~g["success"], "_score"].to_numpy()
        succ = g.loc[g["success"], "_score"].to_numpy()
        if len(fail) < 3 or len(succ) < 3:
            return pd.Series({"auroc": np.nan, "lo": np.nan, "hi": np.nan,
                              "n_fail": len(fail), "n_succ": len(succ)})
        u = stats.mannwhitneyu(fail, succ, alternative="greater").statistic
        a = u / (len(fail) * len(succ))
        boots = []
        rng = np.random.default_rng(0)
        for _ in range(2000):
            f = rng.choice(fail, len(fail)); s = rng.choice(succ, len(succ))
            uu = stats.mannwhitneyu(f, s, alternative="greater").statistic
            boots.append(uu / (len(f) * len(s)))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        return pd.Series({"auroc": a, "lo": lo, "hi": hi, "n_fail": len(fail), "n_succ": len(succ)})

    if by:
        return d.groupby(by).apply(_one).reset_index()
    return _one(d).to_frame().T


def early_warning(df: pd.DataFrame, judge: str = "lss",
                  fracs: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0),
                  by: str = "suite") -> pd.DataFrame:
    """Detection curves: judge sees only the first X% of each episode's surprise curve.

    Uses the same scalar definition as the episode score (reads scalar_def written by
    rewrite_lss_scalar.py; falls back to the pre-registered max). Reported per suite —
    raw surprise is NOT comparable across scenes (Jul 15 finding).
    CAVEAT for the paper: k = frac * len(own curve) leaks episode length; the clean
    fixed-horizon version lives in scripts/gate1_variants.py (prefix-N features).
    """
    d = df[~df["excluded"]].copy()
    rows = []
    for suite, g in d.groupby(by):
        for frac in fracs:
            scores, labels = [], []
            for _, r in g.iterrows():
                lss = r["judge_scores"].get(judge, {})
                curve = lss.get("per_step")
                if not curve:
                    continue
                k = max(1, int(len(curve) * frac))
                if "neg_full_mean" in lss.get("scalar_def", ""):
                    scores.append(-float(np.mean(curve[:k])))
                else:
                    scores.append(float(max(curve[:k])))
                labels.append(0 if r["success"] else 1)
            s, y = np.asarray(scores), np.asarray(labels)
            if y.sum() >= 3 and (1 - y).sum() >= 3:
                u = stats.mannwhitneyu(s[y == 1], s[y == 0], alternative="greater").statistic
                rows.append({by: suite, "frac_seen": frac,
                             "auroc": u / ((y == 1).sum() * (y == 0).sum()), "n": len(y)})
    return pd.DataFrame(rows)


# ---------- claim 2: ranking parity + cost ----------

def policy_ranking(df: pd.DataFrame, judge: str, by: str = "suite") -> pd.DataFrame:
    """Spearman correlation between judge-implied policy ranking and ground-truth ranking."""
    d = _valid(df, judge)
    rows = []
    for key, g in d.groupby(by):
        truth = g.groupby("policy_id")["success"].mean()          # higher = better
        implied = -g.groupby("policy_id")["_score"].mean()        # lower failure score = better
        if len(truth) >= 2:
            rho, p = stats.spearmanr(truth, implied.reindex(truth.index))
            rows.append({by: key, "spearman": rho, "p": p, "n_policies": len(truth)})
    return pd.DataFrame(rows)


def cost_ledger(df: pd.DataFrame, gpu_dollar_per_hour: float) -> pd.DataFrame:
    """$ per 1,000 episode evaluations, per judge. The x-axis of the money chart."""
    rows = []
    for judge in ("lss", "vlm", "generative"):
        gpu_s = df["judge_scores"].apply(lambda d: d.get(judge, {}).get("cost_gpu_s", np.nan)).dropna()
        if len(gpu_s):
            rows.append({"judge": judge, "n": len(gpu_s),
                         "gpu_s_per_episode": gpu_s.mean(),
                         "usd_per_1k": gpu_s.mean() * 1000 / 3600 * gpu_dollar_per_hour})
    return pd.DataFrame(rows)


# ---------- the corpus product: calibration ----------

def calibration_table(df: pd.DataFrame, judge: str, bins: int = 10) -> pd.DataFrame:
    """Score -> empirical failure probability. This table IS the sellable trust artifact:
    'episodes scoring in [0.4, 0.5) failed 78% of the time (n=214)'."""
    d = _valid(df, judge)
    d["_bin"] = pd.qcut(d["_score"], q=bins, duplicates="drop")
    out = d.groupby("_bin", observed=True).agg(
        n=("success", "size"),
        fail_rate=("success", lambda s: 1 - s.mean()),
    ).reset_index()
    out["judge"] = judge
    return out


# ---------- gate check ----------

def gate1(df: pd.DataFrame, threshold: float = 0.70) -> bool:
    per_suite = auroc(df, "lss", by="suite")
    best = per_suite["auroc"].max()
    verdict = bool(best >= threshold)
    print(f"[GATE 1] best suite AUROC = {best:.3f} (threshold {threshold}) -> "
          f"{'PASS: Plan A confirmed' if verdict else 'FAIL: variants till Jul 13 noon, else Plan B (D&B track)'}")
    print(per_suite.to_string(index=False))
    return verdict
