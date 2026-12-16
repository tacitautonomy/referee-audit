#!/usr/bin/env python3
"""Recompute every number in the paper from the per-episode files under data/.
Inputs: data/per_episode_main.csv (terminated protocol), data/per_episode_rtc.csv and data/per_episode_rtc_pi05.csv
(run-to-cap), data/per_episode_prefix_single_pass.csv and data/per_episode_curves_single_pass.jsonl (archived
single-pass curves), data/ablation_raw_scores.csv, data/k20vlm_pi05.csv, data/labels/*.csv. Needs numpy and pandas only.
Run from repo root:  python scripts/camera_ready_numbers.py
Writes paper/camera-ready/numbers.json. No number enters the paper except from that file."""
import json, numpy as np, pandas as pd
def spearmanr(a, b):
    # Spearman rho via ranks; p from the t approximation is not needed for the paper, so only rho is reported.
    ra, rb = pd.Series(np.asarray(a, float)).rank().values, pd.Series(np.asarray(b, float)).rank().values
    return float(np.corrcoef(ra, rb)[0, 1]), float('nan')
SEED, NBOOT = 7, 2000

def auroc(y, s):
    """Mann-Whitney AUROC with ties counted half. None if fewer than 5 failures or 2 successes."""
    y, s = np.asarray(y, bool), np.asarray(s, float)
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos < 5 or nneg < 2: return None
    neg = np.sort(s[~y]); pos = s[y]
    lo, hi = np.searchsorted(neg, pos, "left"), np.searchsorted(neg, pos, "right")
    return float((lo + 0.5*(hi-lo)).sum() / (npos*nneg))

def auprc(y, s):
    y, s = np.asarray(y, bool), np.asarray(s, float)
    o = np.argsort(-s, kind="mergesort"); y = y[o]
    tp = np.cumsum(y); prec = tp/np.arange(1, len(y)+1)
    return float((prec*y).sum()/y.sum())

def paired(g, a, b, rng):
    """Task-clustered paired bootstrap of AUROC(a) - AUROC(b) on identical episodes."""
    obs = auroc(g.fail, g[a]) - auroc(g.fail, g[b])
    groups = [(x.fail.values, x[a].values, x[b].values) for _, x in g.groupby("task_id")]
    d = []
    for _ in range(NBOOT):
        pick = rng.integers(0, len(groups), len(groups))
        f = np.concatenate([groups[i][0] for i in pick]); xa = np.concatenate([groups[i][1] for i in pick]); xb = np.concatenate([groups[i][2] for i in pick])
        x, y = auroc(f, xa), auroc(f, xb)
        if x is not None and y is not None: d.append(x-y)
    d = np.array(d)
    p = max(min(1.0, 2*min((d <= 0).mean(), (d >= 0).mean())), 1/NBOOT)
    return dict(observed=obs, boot_median=float(np.median(d)), ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], p=float(p), n_boot=int(len(d)))

R = lambda x: None if x is None else round(x, 6)   # 6 dp so that 2- and 3-dp formatting downstream never double-rounds
out = {"meta": {"seed": SEED, "n_boot": NBOOT, "p_floor": 1/NBOOT, "min_failures_per_cell": 5,
                "bootstrap_note": "resamples with fewer than 5 failures or 2 successes are discarded; n_boot in each block is the number retained", "labels": "v0=submitted LED; 2p=two-pass LED; rtc=run-to-cap"}}

# ---------- main (terminated) corpus ----------
m = pd.read_csv("data/per_episode_main.csv"); m["fail"] = ~m.success.astype(bool)
out["corpus"] = {"terminated_episodes": int(len(m)), "terminated_failures": int(m.fail.sum()),
                 "per_policy": {p: {"n": int(len(g)), "fail": int(g.fail.sum()), "success_rate": R(1-g.fail.mean())} for p, g in m.groupby("policy_id")}}
cells, rng = {}, np.random.default_rng(SEED)
for (p, s), g in m.groupby(["policy_id", "suite"]):
    c = {"n": int(len(g)), "fail": int(g.fail.sum()), "fail_rate": R(g.fail.mean())}
    for k, col in [("duration", "n_steps"), ("led_v0", "led_v0"), ("led_2p", "led_2p"), ("vlm", "vlm"), ("vlm2", "vlm2")]:
        c["auroc_"+k] = R(auroc(g.fail, g[col]))
    if c["auroc_led_2p"] is not None:
        c["paired_led2p_minus_vlm"] = paired(g, "led_2p", "vlm", rng)
        c["auprc_led_2p"], c["auprc_vlm"] = R(auprc(g.fail, g.led_2p)), R(auprc(g.fail, g.vlm))
    cells[f"{p}/{s}"] = c
tested = sorted([k for k, c in cells.items() if "paired_led2p_minus_vlm" in c], key=lambda k: cells[k]["paired_led2p_minus_vlm"]["p"])
run = 0.0   # Holm step-down: adjusted p-values are made monotone (running maximum)
for i, k in enumerate(tested):
    run = max(run, min(1.0, cells[k]["paired_led2p_minus_vlm"]["p"]*(len(tested)-i)))
    cells[k]["paired_led2p_minus_vlm"]["holm_p"] = float(run)
out["terminated_cells"] = cells; out["n_tested_cells"] = len(tested)
for name, col in [("vlm", "vlm"), ("vlm2", "vlm2")]:
    hi = m[m[col] > 0.92]; band = m[(m[col] >= 0.92) & (m[col] <= 0.98)]
    out["saturation_"+name] = {"share_above_0.92": R(len(hi)/len(m)), "fail_rate_above_0.92": R(hi.fail.mean()),
                               "n_band_0.92_0.98": int(len(band)), "fail_rate_band_0.92_0.98": R(band.fail.mean()), "base_fail_rate": R(m.fail.mean())}

# ---------- run-to-cap sets ----------
def rtc_block(df, by_task=False):
    df = df.copy(); df["fail"] = ~df.success_ever.astype(bool); ff = ~df.success_final.astype(bool)
    b = {"n": int(len(df)), "fail": int(df.fail.sum()), "fail_rate": R(df.fail.mean()),
         "n_steps_min": int(df.n_steps.min()), "n_steps_max": int(df.n_steps.max()), "padded": int((df.padded > 0).sum()),
         "overrun": int((df.success_ever.astype(bool) & ff).sum()), "n_success": int((~df.fail).sum())}
    b["overrun_share_of_successes"] = R(b["overrun"]/b["n_success"])
    for k, col in [("duration", "n_steps"), ("led_full", "led"), ("led_k20", "led_k20"), ("vlm", "vlm"), ("framediff_global", "fd_g"), ("framediff_toppatch", "fd_t")]:
        b["auroc_"+k] = R(auroc(df.fail, df[col])) if df[col].nunique() > 1 else 0.5
    b["label_success_final"] = {"fail": int(ff.sum()), "auroc_led_full": R(auroc(ff, df.led)), "auroc_vlm": R(auroc(ff, df.vlm))}
    s = df[~df.fail]; idle = s.n_steps - s.first_success_step
    b["median_first_success_step"] = float(s.first_success_step.median())
    for k, col in [("led_full", "led"), ("led_k20", "led_k20")]:
        r, p = spearmanr(s[col], idle); b["spearman_idle_"+k] = {"rho": R(float(r)), "n": int(len(s))}
    rg = np.random.default_rng(SEED)
    b["paired_ledfull_minus_vlm"] = paired(df, "led", "vlm", rg); b["paired_ledk20_minus_vlm"] = paired(df, "led_k20", "vlm", rg)
    if by_task:
        b["per_task"] = {int(t): {"fail": int(g.fail.sum()), "auroc_led_full": R(auroc(g.fail, g.led)), "auroc_led_k20": R(auroc(g.fail, g.led_k20)), "auroc_vlm": R(auroc(g.fail, g.vlm))}
                         for t, g in df.groupby("task_id") if g.fail.sum() >= 5}
        b["fail_per_task"] = {int(t): int(g.fail.sum()) for t, g in df.groupby("task_id")}
    return b
o = pd.read_csv("data/per_episode_rtc.csv")
out["rtc_openvla"] = {s: rtc_block(g) for s, g in o.groupby("suite")}
out["rtc_openvla"]["total"] = {"n": int(len(o)), "fail": int((~o.success_ever.astype(bool)).sum()), "overrun": int((o.success_ever.astype(bool) & ~o.success_final.astype(bool)).sum())}
p5 = pd.read_csv("data/per_episode_rtc_pi05.csv")   # merged run-to-cap manifests (LED, VLM, pixel change); video paths removed
assert len(p5) == 1100 and p5.duplicated(["task_id", "seed"]).sum() == 0
out["rtc_pi05_goal"] = rtc_block(p5, by_task=True)
out["corpus"]["rtc_episodes"] = int(len(o) + len(p5)); out["corpus"]["total_episodes"] = int(len(m) + len(o) + len(p5))

# ---------- Sections 5-6 additions (Dec 14) ----------
def rho(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 10 or np.unique(a).size < 2 or np.unique(b).size < 2: return None
    return R(spearmanr(a, b)[0])
# (a) termination statistics per terminated cell: do failures always reach the cap? how long are successes?
#     and, among successes only, does each judge's failure score rise with episode length?
tot_fail_at_cap = 0
for (p, s_), g in m.groupby(["policy_id", "suite"]):
    c = cells[f"{p}/{s_}"]; fl, su = g[g.fail], g[~g.fail]
    cap = int(fl.n_steps.max()) if len(fl) else None
    c["cap_steps"] = cap
    c["failures_at_cap"] = int((fl.n_steps == cap).sum()) if len(fl) else 0
    tot_fail_at_cap += c["failures_at_cap"]
    if len(su):
        c["success_steps_min_median_max"] = [int(su.n_steps.min()), float(su.n_steps.median()), int(su.n_steps.max())]
        c["successes_at_or_above_cap"] = int((su.n_steps >= cap).sum()) if cap else None
        c["spearman_score_vs_steps_among_successes"] = {k: rho(su[k], su.n_steps) for k in ["led_2p", "led_v0", "vlm", "vlm2"]}
out["termination"] = {"failures_total": int(m.fail.sum()), "failures_at_cell_cap": int(tot_fail_at_cap)}
# (b) 20-window prefix (first 100 frames) on the terminated corpus. v0 curves only; episodes with fewer than
#     20 windows (shorter than 101 steps) are dropped, which removes the fastest successes ("support").
k = pd.read_csv("data/per_episode_prefix_single_pass.csv")[["episode_id", "led_k20_v0"]]
mk = m.merge(k, on="episode_id", how="left"); assert len(mk) == len(m)
k20 = {}
for (p, s_), g in mk.groupby(["policy_id", "suite"]):
    h = g.dropna(subset=["led_k20_v0"]); a = auroc(h.fail, h.led_k20_v0)
    if a is None or cells[f"{p}/{s_}"]["auroc_led_2p"] is None: continue
    k20[f"{p}/{s_}"] = {"support": R(len(h)/len(g)), "n": int(len(h)), "fail": int(h.fail.sum()),
                         "successes_dropped": int((~g.fail).sum() - (~h.fail).sum()), "failures_dropped": int(g.fail.sum() - h.fail.sum()),
                         "auroc_led_k20_v0": R(a), "auroc_led_full_v0_same_episodes": R(auroc(h.fail, h.led_v0)),
                         "auroc_duration_same_episodes": R(auroc(h.fail, h.n_steps))}
out["k20_terminated_v0"] = k20
# (c) VLM (Qwen3-VL-8B) shown only the first-100-frame prefix, pi0.5 terminated episodes
kv = pd.read_csv("data/k20vlm_pi05.csv")[["episode_id", "k20vlm"]]
mv = mk.merge(kv, on="episode_id", how="inner"); kvo = {}
for s_, g in mv.groupby("suite"):
    h = g.dropna(subset=["led_k20_v0"])
    kvo[s_] = {"n_all": int(len(g)), "fail_all": int(g.fail.sum()), "auroc_vlm_prefix_all_episodes": R(auroc(g.fail, g.k20vlm)),
               "n_support": int(len(h)), "auroc_vlm_prefix_support": R(auroc(h.fail, h.k20vlm)), "auroc_led_k20_v0_support": R(auroc(h.fail, h.led_k20_v0))}
out["k20_vlm_pi05_terminated"] = kvo
# (d) run-to-cap: Holm over the three full-episode paired tests; LED vs frame-difference rank agreement
blocks = [("rtc_openvla/libero_goal", out["rtc_openvla"]["libero_goal"], o[o.suite == "libero_goal"]),
          ("rtc_openvla/libero_spatial", out["rtc_openvla"]["libero_spatial"], o[o.suite == "libero_spatial"]),
          ("rtc_pi05_goal", out["rtc_pi05_goal"], p5)]
run = 0.0
for i, (name, b, df) in enumerate(sorted(blocks, key=lambda t: t[1]["paired_ledfull_minus_vlm"]["p"])):
    run = max(run, min(1.0, b["paired_ledfull_minus_vlm"]["p"]*(3-i)))
    b["paired_ledfull_minus_vlm"]["holm_p"] = float(run)
for name, b, df in blocks:
    b["spearman_led_vs_framediff_global"] = rho(df.led, df.fd_g)
    b["spearman_led_vs_vlm"] = rho(df.led, df.vlm)
    su = df[df.success_ever.astype(bool)]; fl = df[~df.success_ever.astype(bool)]
    b["framediff_global_median_success_vs_failure"] = [R(float(-su.fd_g.median())), R(float(-fl.fd_g.median()))]  # raw mean abs pixel change
    b["first_success_step_quartiles"] = [float(su.first_success_step.quantile(q)) for q in (0.25, 0.5, 0.75)]
    b["successes_done_by_frame_100"] = int((su.first_success_step <= 100).sum())

# (e) summaries used in the prose
ss = {}
for j in ["led_2p", "vlm"]:
    v = [cells[k_]["spearman_score_vs_steps_among_successes"][j] for k_ in tested]
    ss[j] = {"n_cells": len(v), "n_positive": int(sum(x > 0 for x in v)), "median": R(float(np.median(v))), "min": R(min(v)), "max": R(max(v))}
out["termination"]["score_vs_length_among_successes_tested_cells"] = ss
out["termination"]["successes_at_or_above_cap_total"] = int(sum(c.get("successes_at_or_above_cap") or 0 for c in cells.values()))
d = [cells[k_]["paired_led2p_minus_vlm"] for k_ in tested]
out["terminated_summary"] = {"led2p_minus_vlm_positive_cells": int(sum(x["observed"] > 0 for x in d)), "holm_significant_cells": int(sum(x["holm_p"] < 0.05 for x in d)),
    "raw_p_below_0.05_cells": int(sum(x["p"] < 0.05 for x in d)),
    "led_2p_range": [R(min(cells[k_]["auroc_led_2p"] for k_ in tested)), R(max(cells[k_]["auroc_led_2p"] for k_ in tested))],
    "vlm_range": [R(min(cells[k_]["auroc_vlm"] for k_ in tested)), R(max(cells[k_]["auroc_vlm"] for k_ in tested))],
    "vlm2_range": [R(min(cells[k_]["auroc_vlm2"] for k_ in tested)), R(max(cells[k_]["auroc_vlm2"] for k_ in tested))],
    "duration_range": [R(min(cells[k_]["auroc_duration"] for k_ in tested)), R(max(cells[k_]["auroc_duration"] for k_ in tested))],
    "v0_to_2p_shift": {"min": R(min(cells[k_]["auroc_led_2p"]-cells[k_]["auroc_led_v0"] for k_ in tested)), "max": R(max(cells[k_]["auroc_led_2p"]-cells[k_]["auroc_led_v0"] for k_ in tested)),
                       "median": R(float(np.median([cells[k_]["auroc_led_2p"]-cells[k_]["auroc_led_v0"] for k_ in tested]))), "n_down": int(sum(cells[k_]["auroc_led_2p"] < cells[k_]["auroc_led_v0"] for k_ in tested))}}
# (f) run-to-cap prefix restricted the way the terminated prefix is: keep all failures, keep only successes
#     whose first success comes after frame 100 (i.e. not yet complete inside the prefix)
for name, b, df in blocks:
    ok = (~df.success_ever.astype(bool)) | (df.first_success_step > 100)
    h = df[ok]; fl = ~h.success_ever.astype(bool)
    b["k20_restricted_to_successes_incomplete_at_frame_100"] = {"n": int(len(h)), "n_success_kept": int((~fl).sum()), "auroc_led_k20": R(auroc(fl, h.led_k20)), "auroc_led_full": R(auroc(fl, h.led))}

# ====================== Section 7: calibration (Dec 14) ======================
# Pure numpy: isotonic regression by pool-adjacent-violators on unique scores, prediction by linear
# interpolation between knots and clipping outside the fitted range (same behaviour as
# sklearn.isotonic.IsotonicRegression(out_of_bounds="clip"), which the rebuttal script used).
def iso_fit(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ux, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    my = np.bincount(inv, weights=y)/cnt
    v, w, sz = [], [], []
    for m_, c_ in zip(my, cnt):
        v.append(m_); w.append(c_); sz.append(1)
        while len(v) > 1 and v[-2] > v[-1]:
            tw = w[-2]+w[-1]; tv = (v[-2]*w[-2]+v[-1]*w[-1])/tw; ts_ = sz[-2]+sz[-1]
            v[-2:], w[-2:], sz[-2:] = [tv], [tw], [ts_]
    return ux, np.repeat(v, sz)
def iso_predict(model, x): return np.interp(np.asarray(x, float), model[0], model[1])
def ece(p, y, bins=10):
    """Expected calibration error with (up to) 10 equal-count bins of the predicted probability;
    duplicate bin edges are merged (same definition as the rebuttal script)."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins+1)))
    if len(edges) < 2: return float(abs(p.mean()-y.mean()))
    q = np.clip(np.searchsorted(edges, p, side="left")-1, 0, len(edges)-2)   # (a,b] bins, lowest included
    return float(sum((q == b).mean()*abs(p[q == b].mean()-y[q == b].mean()) for b in np.unique(q)))
CLIP = (1e-4, 1-1e-4)
def oof(df, col, grp, seed, k=5):
    """Out-of-fold isotonic probabilities: whole groups (tasks) are held out together."""
    g_ = df[grp].values; ug = np.unique(g_); r_ = np.random.default_rng(seed); r_.shuffle(ug)
    x, y = df[col].values.astype(float), df.fail.values.astype(float)
    p, ref = np.empty(len(df)), np.empty(len(df))
    for fold in np.array_split(ug, k):
        te = np.isin(g_, fold)
        p[te] = iso_predict(iso_fit(x[~te], y[~te]), x[te]); ref[te] = y[~te].mean()
    return np.clip(p, *CLIP), ref
def cal_block(df, cols, grp, reps=20, nboot=1000, fold_grp=None):
    """Point estimate: mean over `reps` random fold assignments. 95% interval: group-clustered bootstrap in
    which every draw also picks one of the fold assignments at random, so the interval reflects both
    sampling and fold-assignment variation. bss = 1 - Brier/Brier(fold base rate)."""
    y = df.fail.values.astype(float); out_ = {"n": int(len(df)), "fail": int(y.sum()), "base_rate": R(float(y.mean())), "n_groups": int(df[grp].nunique()), "folds": 5, "fold_repeats": reps,
            "folds_hold_out": "whole tasks" if fold_grp is None else "random episodes (tasks shared between fit and test)"}
    gi = [np.where(df[grp].values == g_)[0] for g_ in np.unique(df[grp].values)]
    for name, col in cols:
        E_, B_, S_, allp = [], [], [], []
        for r_ in range(reps):
            p, ref = oof(df, col, fold_grp or grp, SEED + r_)
            allp.append((p, ref)); first = allp[0]
            b, br = float(np.mean((p-y)**2)), float(np.mean((ref-y)**2))
            E_.append(ece(p, y)); B_.append(b); S_.append(1-b/br)
        rb = np.random.default_rng(SEED); be, bb, bs = [], [], []
        for _ in range(nboot):
            ix = np.concatenate([gi[i] for i in rb.integers(0, len(gi), len(gi))]); pr_ = allp[rb.integers(0, reps)]
            p, ref, yy = pr_[0][ix], pr_[1][ix], y[ix]
            if yy.min() == yy.max(): continue
            b, br = float(np.mean((p-yy)**2)), float(np.mean((ref-yy)**2))
            be.append(ece(p, yy)); bb.append(b); bs.append(1-b/br)
        ci = lambda a: [R(float(np.percentile(a, 2.5))), R(float(np.percentile(a, 97.5)))]
        out_[name] = {"ece": R(float(np.mean(E_))), "ece_range_over_fold_repeats": [R(min(E_)), R(max(E_))], "ece_boot_ci": ci(be),
                      "brier": R(float(np.mean(B_))), "brier_boot_ci": ci(bb),
                      "bss": R(float(np.mean(S_))), "bss_range_over_fold_repeats": [R(min(S_)), R(max(S_))], "bss_boot_ci": ci(bs),
                      "brier_reference_base_rate": R(float(np.mean((first[1]-y)**2)))}
    return out_
cal = {}
m["tg"] = m.suite + "/" + m.task_id.astype(str)
TJ = [("duration", "n_steps"), ("led_2p", "led_2p"), ("led_v0", "led_v0"), ("vlm", "vlm"), ("vlm2", "vlm2")]
cal["terminated_all_policies"] = cal_block(m, TJ, "tg")
cal["terminated_without_smolvla"] = cal_block(m[m.policy_id != "smolvla_base_zeroshot"], TJ, "tg")
cal["terminated_per_policy"] = {p: cal_block(g, TJ, "tg", reps=10, nboot=400) for p, g in m.groupby("policy_id") if 0 < g.fail.mean() < 1}
RJ = [("led_full", "led"), ("led_prefix", "led_k20"), ("vlm", "vlm"), ("pixel_change", "fd_g")]
p5c = p5.copy(); p5c["fail"] = ~p5c.success_ever.astype(bool); p5c["tg"] = p5c.task_id.astype(str)
oc = o.copy(); oc["fail"] = ~oc.success_ever.astype(bool); oc["tg"] = oc.suite + "/" + oc.task_id.astype(str)
cal["rtc_pi05_goal"] = cal_block(p5c, RJ, "tg")
cal["rtc_openvla_both_suites"] = cal_block(oc, RJ, "tg")
# same analysis with random-episode folds: every task appears in both the fit and the test part
cal["rtc_pi05_goal_episode_folds"] = cal_block(p5c, RJ, "tg", fold_grp="episode_id")
cal["rtc_openvla_both_suites_episode_folds"] = cal_block(oc, RJ, "tg", fold_grp="episode_id")
cal["terminated_all_policies_episode_folds"] = cal_block(m, TJ, "tg", reps=10, nboot=400, fold_grp="episode_id")
cal["rtc_pi05_goal"]["fail_rate_per_task_min_max"] = [R(float(p5c.groupby("tg").fail.mean().min())), R(float(p5c.groupby("tg").fail.mean().max()))]
# raw (unrecalibrated) VLM probabilities: the judge's own stated probability of failure
def raw_block(col):
    p, y = m[col].values.astype(float), m.fail.values.astype(float)
    q = pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False).values
    dec = [{"claimed_min": R(float(p[q == b].min())), "claimed_max": R(float(p[q == b].max())), "observed_fail_rate": R(float(y[q == b].mean())), "n": int((q == b).sum())} for b in range(10)]
    return {"ece_raw": R(ece(p, y)), "brier_raw": R(float(np.mean((p-y)**2))), "brier_base_rate": R(float(np.mean((y.mean()-y)**2))),
            "deciles": dec, "deciles_claiming_above_0.92": int(sum(d_["claimed_min"] > 0.92 for d_ in dec)),
            "lowest_claimed_min_among_deciles_with_observed_above_0.5": R(min([d_["claimed_min"] for d_ in dec if d_["observed_fail_rate"] > 0.5], default=None))}
cal["raw_vlm"] = raw_block("vlm"); cal["raw_vlm2"] = raw_block("vlm2")
# leave-one-policy-out transfer, decile-bin calibration (rebuttal method, deterministic): fit on the other
# policies, apply to the held-out one; then correct for the held-out failure rate (oracle), or refit locally.
def lopo(col):
    res = {}
    for hold in ["openvla_libero", "groot_n15_libero", "pi05_libero"]:
        tr, te = m[m.policy_id != hold], m[m.policy_id == hold]
        edges = np.unique(np.quantile(tr[col], np.linspace(0, 1, 11)))
        rates = tr.groupby(pd.cut(tr[col], edges, labels=False, include_lowest=True)).fail.mean()
        pr = pd.cut(te[col], edges, labels=False, include_lowest=True).map(rates).fillna(rates.mean()).clip(*CLIP).values.astype(float)
        y = te.fail.values.astype(float); ps, pt = tr.fail.mean(), te.fail.mean()
        od = pr/(1-pr)*(pt/(1-pt))/(ps/(1-ps)); pc_ = np.clip(od/(1+od), *CLIP)
        es = []
        for r_ in range(20):
            rr = np.random.default_rng(SEED + r_); idx = rr.permutation(len(te)); tev = te.reset_index(drop=True); e5 = []
            for f_ in np.array_split(idx, 5):
                a, b = tev.drop(index=f_), tev.loc[f_]
                ed = np.unique(np.quantile(a[col], np.linspace(0, 1, 11)))
                r2 = a.groupby(pd.cut(a[col], ed, labels=False, include_lowest=True)).fail.mean()
                p2 = pd.cut(b[col], ed, labels=False, include_lowest=True).map(r2).fillna(a.fail.mean()).clip(*CLIP).values.astype(float)
                e5.append(ece(p2, b.fail.values.astype(float)))
            es.append(float(np.mean(e5)))
        res[hold] = {"n": int(len(te)), "fail_rate_fit": R(float(ps)), "fail_rate_heldout": R(float(pt)), "ece_unadjusted": R(ece(pr, y)), "ece_prior_corrected_oracle": R(ece(pc_, y)),
                     "ece_local_refit_5fold": R(float(np.mean(es))), "mean_predicted_unadjusted": R(float(pr.mean()))}
    return res
cal["transfer_leave_one_policy_out"] = {c_: lopo(c_) for c_ in ["led_2p", "led_v0", "vlm", "vlm2", "n_steps"]}
# triage as ranking: review the top 10% of episodes by score; ties at the cut are split in expectation
def triage(y, sc, frac=0.10):
    y, sc = np.asarray(y, bool), np.asarray(sc, float); n = len(y); k = max(1, int(frac*n))
    t = np.sort(sc)[::-1][k-1]; ab, ti = sc > t, sc == t
    caught = y[ab].sum() + (k-ab.sum())/ti.sum()*y[ti].sum()
    worst = np.sort(sc[y])[0]; full = (sc >= worst).sum()/n     # share that must be reviewed to catch every failure
    return {"n": int(n), "fail": int(y.sum()), "base_rate": R(float(y.mean())), "k": int(k), "failures_in_top_10pct": R(float(caught)), "recall_at_10pct": R(float(caught/y.sum())), "precision_at_10pct": R(float(caught/k)),
            "max_possible_recall_at_10pct": R(float(min(1.0, k/y.sum()))), "review_share_for_full_recall": R(float(full)), "ties_at_cut": int(ti.sum())}
tri = {"terminated": {k_: {j: triage(g.fail, g[j]) for j in ["led_2p", "vlm", "vlm2"]} for k_, g in ((f"{p}/{s_}", g) for (p, s_), g in m.groupby(["policy_id", "suite"])) if k_ in tested}}
tri["rtc"] = {name: {j: triage(~df.success_ever.astype(bool), df[c_]) for j, c_ in [("led_full", "led"), ("led_prefix", "led_k20"), ("vlm", "vlm")]} for name, b, df in blocks}
out["calibration"] = cal; out["triage"] = tri

# ====================== Sections 4 and 8 (Dec 14) ======================
# (g) pre-registration record, recomputed from the archived v0 per-window curves.
#     Pre-registered readout: maximum of the curve (failures look surprising). Revised readout: negative mean.
rows_ = [json.loads(l) for l in open("data/per_episode_curves_single_pass.jsonl")]
cv = pd.DataFrame({"episode_id": [r_["episode_id"] for r_ in rows_], "curve_max": [max(r_["per_step"]) if r_["per_step"] else np.nan for r_ in rows_],
                   "neg_mean": [-float(np.mean(r_["per_step"])) if r_["per_step"] else np.nan for r_ in rows_]})
mc = m.merge(cv, on="episode_id", how="left"); assert len(mc) == len(m) and mc.curve_max.notna().all()
assert float(np.abs(mc.neg_mean - mc.led_v0).max()) < 1e-5       # archived curves reproduce the v0 score
ov = {s_: g for s_, g in mc[mc.policy_id == "openvla_libero"].groupby("suite")}
out["preregistration"] = {"note": "OpenVLA only; selection suite = libero_spatial; v0 curves",
    "max_of_curve_auroc": {s_: R(auroc(g.fail, g.curve_max)) for s_, g in ov.items()},
    "neg_mean_v0_auroc": {s_: R(auroc(g.fail, g.led_v0)) for s_, g in ov.items()},
    "neg_mean_2p_auroc": {s_: R(auroc(g.fail, g.led_2p)) for s_, g in ov.items()}}
# (h) LED configuration ablation (v0, terminated, stratified subset: 8 failures + 8 successes per cell)
ab = pd.read_csv("data/ablation_raw_scores.csv"); abl = {"n_episodes": int(ab.episode_id.nunique()), "cells": {}}
for (p, s_), g in ab.groupby(["policy_id", "suite"]):
    r_ = {c_: auroc(h.fail.astype(bool), h.score) for c_, h in g.groupby("config")}
    if all(v is not None for v in r_.values()): abl["cells"][f"{p}/{s_}"] = {c_: R(v) for c_, v in r_.items()} | {"n": int(g.episode_id.nunique()), "fail": int(g[g.config == "cosine_top10"].fail.astype(bool).sum())}
for c_ in ["cosine_top10", "l2_top10", "cosine_mean", "l2_mean"]:
    abl["mean_over_cells_" + c_] = R(float(np.mean([v[c_] for v in abl["cells"].values()])))
abl["n_cells"] = len(abl["cells"])
abl["mean_abs_change_cosine_to_l2_top10"] = R(float(np.mean([abs(v["cosine_top10"]-v["l2_top10"]) for v in abl["cells"].values()])))
abl["cells_where_plain_mean_is_lower_cosine"] = int(sum(v["cosine_mean"] < v["cosine_top10"] for v in abl["cells"].values()))
abl["spatial_cells_plain_mean_cosine"] = {k_: v["cosine_mean"] for k_, v in abl["cells"].items() if k_.endswith("libero_spatial")}
abl["spatial_cells_top10_cosine"] = {k_: v["cosine_top10"] for k_, v in abl["cells"].items() if k_.endswith("libero_spatial")}
out["led_config_ablation_v0"] = abl
# (i) failure phenotype labels (annotator 1: all labeled failures; annotator 2: 30-episode subsample)
EXEC, DEC = {"fumble", "near-miss", "stuck", "collateral"}, {"wrong-target", "incomplete-sequence", "overrun"}
def labs(path, src):
    d_ = pd.read_csv(path); d_["source"] = src; d_["lab"] = d_["failure label / comments"].str.lower().str.strip()
    d_["all"] = d_.lab.apply(lambda t: [x.strip() for x in t.split(",")]); d_["primary"] = d_["all"].str[0]
    d_["suite"] = d_.video.str.extract(r"(libero_[a-z0-9]+?)_\d+/")[0]; d_["task"] = d_.video.str.extract(r"libero_[a-z0-9]+?_(\d+)/")[0]
    return d_
L1 = pd.concat([labs("data/labels/groot_failures.csv", "groot"), labs("data/labels/pi05_failures.csv", "pi05")], ignore_index=True)
chan = lambda x: "execution" if x in EXEC else "decision" if x in DEC else x
ph = {"n_labeled": int(len(L1))}
for src, g in L1.groupby("source"):
    anyc = {}
    for a_ in g["all"]:
        for x in set(a_): anyc[x] = anyc.get(x, 0) + 1
    ph[src] = {"n": int(len(g)), "primary_counts": {k_: int(v) for k_, v in g.primary.value_counts().items()}, "any_mention_counts": anyc,
               "primary_channel_counts": {k_: int(v) for k_, v in g.primary.map(chan).value_counts().items()},
               "n_per_suite": {k_: int(v) for k_, v in g.suite.value_counts().items()}}
gg_ = L1[(L1.source == "groot") & (L1.suite == "libero_goal")]
ph["groot"]["goal_suite"] = {"n": int(len(gg_)), "primary_wrong_target": int((gg_.primary == "wrong-target").sum())}
ovr = L1[(L1.source == "pi05") & L1["all"].apply(lambda a_: "overrun" in a_)]
ph["pi05"]["overrun_any_mention"] = {"n": int(len(ovr)), "suite_task": sorted(set(ovr.suite + "/" + ovr.task))}
A2 = pd.read_csv("data/labels/annotator2.csv"); A2["p2"] = A2.primary_label.str.lower().str.strip()
J = A2.merge(L1[["video", "primary", "lab"]], on="video", how="left"); assert J.primary.notna().all() and len(J) == len(A2)
def agree(x, y):
    x, y = np.asarray(x), np.asarray(y); cats = sorted(set(x) | set(y)); po = float((x == y).mean()); pe = float(sum((x == c_).mean()*(y == c_).mean() for c_ in cats))
    return {"agreement": R(po), "n_agree": int((x == y).sum()), "kappa": R((po-pe)/(1-pe))}
ph["second_annotator"] = {"n": int(len(J)), "n_per_source": {k_: int(v) for k_, v in J.source.value_counts().items()},
    "primary_first_listed": agree(J.primary, J.p2), "exact_full_label_string": agree(J.lab, J.p2),
    "channel_primary_first_listed": agree(J.primary.map(chan), J.p2.map(chan)),
    "groot_goal_in_subsample": int(J.video.str.contains("GROOT libero_goal").sum()),
    "groot_goal_wrong_target_by_second": int((J.video.str.contains("GROOT libero_goal") & (J.p2 == "wrong-target")).sum()),
    "disagreements_primary_first_listed": [{"video": r_.video, "annotator1": r_.lab, "annotator2": r_.p2} for r_ in J.itertuples() if r_.primary != r_.p2]}
out["phenotypes"] = ph

# ====================== additions after external review (Dec 15) ======================
# run-to-cap: precision-recall, and the VLM's stated (unrecalibrated) probabilities
for name, b, df in blocks:
    y = (~df.success_ever.astype(bool)).values; v = df.vlm.values.astype(float); yf = y.astype(float)
    b["auprc_led_full"], b["auprc_vlm"] = R(auprc(y, df.led.values)), R(auprc(y, v))
    hi_ = v > 0.92
    b["raw_vlm"] = {"share_above_0.92": R(float(hi_.mean())), "fail_rate_above_0.92": R(float(yf[hi_].mean())), "base_fail_rate": R(float(yf.mean())),
                    "ece_raw": R(ece(v, yf)), "brier_raw": R(float(np.mean((v-yf)**2))), "brier_base_rate": R(float(np.mean((yf.mean()-yf)**2)))}
ro_all = pd.concat([o[o.suite == "libero_goal"], o[o.suite == "libero_spatial"]]); yo = (~ro_all.success_ever.astype(bool)).values.astype(float); vo = ro_all.vlm.values.astype(float)
out["rtc_openvla"]["total"]["raw_vlm"] = {"share_above_0.92": R(float((vo > 0.92).mean())), "fail_rate_above_0.92": R(float(yo[vo > 0.92].mean())), "base_fail_rate": R(float(yo.mean())),
                                          "ece_raw": R(ece(vo, yo)), "brier_raw": R(float(np.mean((vo-yo)**2))), "brier_base_rate": R(float(np.mean((yo.mean()-yo)**2)))}
# failure labels: how many episodes carry a second label; disagreements under each definition
for src, g in L1.groupby("source"):
    ph[src]["n_with_second_label"] = int((g["all"].str.len() > 1).sum())
ph["n_with_second_label"] = int((L1["all"].str.len() > 1).sum())
ph["second_annotator"]["n_disagree_exact_full_label_string"] = int(len(J) - ph["second_annotator"]["exact_full_label_string"]["n_agree"])
import os; os.makedirs("paper/camera-ready", exist_ok=True)
json.dump(out, open("paper/camera-ready/numbers.json", "w"), indent=1)
print("wrote paper/camera-ready/numbers.json")
