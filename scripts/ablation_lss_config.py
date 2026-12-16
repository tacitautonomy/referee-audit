"""A1: LSS config ablation — is the finding a config artifact?

Rescores a stratified subset under 4 configs: {cosine, l2} x {top-10% patches, plain mean}.
Production = cosine+top10. Scalar is always -mean(curve) (the validated readout).
Writes NOTHING to the corpus; results to corpus_out/tbl_config_ablation.csv.

Subset: per (policy, suite) cell (excl. SmolVLA: no successes), up to 8 failures + 8
successes, seeded. ~190 episodes x 4 configs ~= 2-2.5h on the A100 (one model load, config
mutated between passes).

Run (box, referee-venv, GPU, tmux):  python -u scripts/ablation_lss_config.py
"""
import numpy as np
import pandas as pd
import yaml
from scipy import stats
from tqdm import tqdm

from referee.judges.latent_surprise import LatentSurpriseJudge
from referee.schema import EpisodeRecord, load_corpus, corpus_path

RNG = np.random.default_rng(20260722)
PER_CLASS = 8
CONFIGS = {
    "cosine_top10": {},                                        # production
    "cosine_mean":  {"patch_topk_frac": 1.0},
    "l2_top10":     {"error_metric": "l2"},
    "l2_mean":      {"error_metric": "l2", "patch_topk_frac": 1.0},
}

cfg = yaml.safe_load(open("configs/experiment.yaml"))
df = load_corpus(corpus_path(cfg["output_dir"], f"{cfg['run_name']}_rollouts"))
df = df[(~df.excluded) & (df.policy_id != "smolvla_base_zeroshot")].copy()
df["fail"] = ~df.success

# stratified sample
rows = []
for (pid, suite), g in df.groupby(["policy_id", "suite"]):
    for cls in (True, False):
        pool = g[g.fail == cls]
        take = pool.iloc[RNG.permutation(len(pool))[:PER_CLASS]]
        rows.append(take)
sub = pd.concat(rows).drop_duplicates("episode_id")
print(f"[ablation] subset: {len(sub)} episodes over {sub.groupby(['policy_id','suite']).ngroups} cells")

judge = LatentSurpriseJudge(dict(cfg["judges"]["lss"]))
judge.load()

records = []
for name, overrides in CONFIGS.items():
    judge.config = {**cfg["judges"]["lss"], **overrides, "scalar": "neg_full_mean"}
    for _, r in tqdm(sub.iterrows(), total=len(sub), desc=name):
        rec = EpisodeRecord(**{k: r[k] for k in r.index if k in EpisodeRecord.__dataclass_fields__})
        js = judge.score_episode(rec)
        records.append({"config": name, "episode_id": r.episode_id, "policy_id": r.policy_id,
                        "suite": r.suite, "fail": bool(r.fail), "score": js.score})

S = pd.DataFrame(records)
S.to_csv("corpus_out/ablation_raw_scores.csv", index=False)


def auroc(f, s):
    if len(f) < 3 or len(s) < 3:
        return np.nan
    u = stats.mannwhitneyu(f, s, alternative="greater").statistic
    return u / (len(f) * len(s))


out = []
for (name, pid, suite), g in S.groupby(["config", "policy_id", "suite"]):
    out.append({"config": name, "policy": pid, "suite": suite,
                "auroc": round(auroc(g.loc[g.fail, "score"], g.loc[~g.fail, "score"]), 3),
                "n": len(g)})
T = pd.DataFrame(out).pivot_table(index=["policy", "suite"], columns="config", values="auroc")
print("\n== CONFIG ABLATION: AUROC per cell (n=8+8 per cell — coarse by design) ==")
print(T.round(3).to_string())
T.to_csv("corpus_out/tbl_config_ablation.csv")

print("\n== Cross-config agreement (mean |delta| vs production, per config) ==")
base = T["cosine_top10"]
for c in T.columns:
    if c != "cosine_top10":
        print(f"  {c}: mean|Δ|={float((T[c]-base).abs().mean()):.3f}  "
              f"max|Δ|={float((T[c]-base).abs().max()):.3f}")
print("""
Reading (pre-committed): finding is config-robust if every variant stays same-side of 0.5
in (nearly) all cells and mean|Δ| <~ 0.08 (n=16/cell noise floor is real; direction matters
more than digits). One variant collapsing toward 0.5 across cells => that knob mattered;
report which and why in the ablation paragraph either way.
[saved] corpus_out/tbl_config_ablation.csv + ablation_raw_scores.csv""")
