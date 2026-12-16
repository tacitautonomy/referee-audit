#!/usr/bin/env python3
"""Paper figures from local CSVs (KDD sprint). Outputs PDF (LaTeX) + PNG (preview).
F2: regime heatmaps LED|VLM. F3a: VLM reliability dumbbell. F4: LOPO transfer 3-panel.
F3b (LED full-corpus deciles) pending tbl_led_deciles.csv from box; slot reserved.
Usage: python paper_figures.py <csv_dir> <out_dir>
"""
import sys, os
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

CSV, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
mpl.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "pdf.fonttype": 42, "ps.fonttype": 42, "figure.dpi": 200,
    "axes.spines.top": False, "axes.spines.right": False,
})
BLUE, ORANGE, GREEN, GREY = "#0173b2", "#de8f05", "#029e73", "#999999"
SUITES = ["spatial", "object", "goal", "10"]
SUITE_LBL = ["Spatial", "Object", "Goal", "Long-10"]
POLS = ["openvla", "groot_n15", "pi05"]
POL_LBL = ["OpenVLA\n(74.6%)", "GR00T N1.5\n(64.3%)", "$\\pi_{0.5}$\n(97.1%)"]

def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)

# ---------- F2: regime heatmaps ----------
rt = pd.read_csv(os.path.join(CSV, "regime_table.csv"))
rt["policy"] = rt["policy"].str.replace(" (0-shot)", "", regex=False)
def grid(col):
    g = np.full((len(POLS), len(SUITES)), np.nan)
    for i, p in enumerate(POLS):
        for j, s in enumerate(SUITES):
            r = rt[(rt.policy == p) & (rt.suite == s)]
            if len(r) and pd.notna(r[col].iloc[0]):
                g[i, j] = float(r[col].iloc[0])
    return g
fig, axes = plt.subplots(1, 2, figsize=(7.0, 1.9), constrained_layout=True)
for ax, col, title in zip(axes, ["lss_inv", "vlm"], ["LED (latent judge)", "VLM judge"]):
    g = grid(col)
    m = np.ma.masked_invalid(g)
    im = ax.imshow(m, cmap="viridis", vmin=0.45, vmax=1.0, aspect="auto")
    for i in range(g.shape[0]):
        for j in range(g.shape[1]):
            if np.isnan(g[i, j]):
                ax.text(j, i, "n/a", ha="center", va="center", color=GREY, fontsize=7)
            else:
                ax.text(j, i, f"{g[i,j]:.2f}", ha="center", va="center",
                        color="white" if g[i, j] < 0.80 else "black", fontsize=7.5)
    ax.set_xticks(range(4), SUITE_LBL)
    ax.set_yticks(range(3), POL_LBL if ax is axes[0] else [""] * 3)
    ax.set_title(title, pad=3)
    ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
fig.colorbar(im, ax=axes, shrink=0.85, label="AUROC", pad=0.015)
save(fig, "fig2_regime_grid")

# ---------- F3a: VLM reliability dumbbell ----------
vc = pd.read_csv(os.path.join(CSV, "tbl_vlm_calibration_full-29f0ff8a.csv"))
lo = vc["_bin"].str.extract(r"\(([-\d.e]+),")[0].astype(float).clip(lower=0)
hi = vc["_bin"].str.extract(r",\s*([-\d.e]+)\]")[0].astype(float)
obs = vc["fail_rate"].values
fig, ax = plt.subplots(figsize=(3.4, 2.6), constrained_layout=True)
y = np.arange(len(vc))
for i in range(len(vc)):
    w = max(hi[i] - lo[i], 0.006)  # minimum visible width for saturated top bins
    ax.plot([lo[i], lo[i] + w], [y[i], y[i]], color=BLUE, lw=3, solid_capstyle="butt",
            alpha=0.85, zorder=2, label="claimed range" if i == 0 else None)
    ax.plot([min(hi[i], obs[i] + 0.004), obs[i]], [y[i], y[i]], color=GREY, lw=0.6,
            ls=":", zorder=1)
ax.scatter(obs, y, color=ORANGE, s=18, zorder=3, label="observed failure rate")
ax.axvline(0.243, color=GREEN, lw=0.8, ls="--", zorder=1)
ax.text(0.255, 0.0, "corpus base rate 24.3%", color=GREEN, fontsize=6.3,
        va="center", ha="left")
ax.annotate("claims 92–98%, fails 7.0%", xy=(obs[3] + 0.012, 3), xytext=(0.36, 5.1),
            fontsize=6.5, va="center",
            arrowprops=dict(arrowstyle="-", lw=0.6, color="black"))
ax.text(0.985, 6.5, "D5–D10 claimed\nranges all lie\nabove 0.98",
        fontsize=6.0, ha="right", va="center", color=BLUE)
ax.set_yticks(y, [f"D{i+1}" for i in y])
ax.set_ylabel("VLM score decile (equal count, n=440)")
ax.set_xlabel("failure probability")
ax.set_xlim(-0.02, 1.02); ax.invert_yaxis()
ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.42), ncol=2, frameon=False)
save(fig, "fig3a_vlm_reliability")

# ---------- F4: LOPO transfer ----------
files = {"OpenVLA": "lopo_detail_openvla_libero.csv",
         "GR00T N1.5": "lopo_detail_groot_n15_libero.csv",
         "$\\pi_{0.5}$": "lopo_detail_pi05_libero.csv"}
ece = {"OpenVLA": (0.083, True), "GR00T N1.5": (0.146, False), "$\\pi_{0.5}$": (0.189, False)}
fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.8), sharey=True, constrained_layout=True)
for ax, (name, fn) in zip(axes, files.items()):
    d = pd.read_csv(os.path.join(CSV, fn))
    x = d.iloc[:, 1].values  # bin index column
    ax.bar(x, d["actual_fail_rate"], color=BLUE, alpha=0.75, width=0.75,
           label="observed on held-out")
    ax.plot(x, d["predicted"], color=ORANGE, marker="o", ms=3, lw=1.2,
            label="calibrated prediction\n(fit on other 3 policies)")
    e, mono = ece[name]
    ax.set_title(f"held out: {name}\nECE {e:.3f}" + ("" if mono else " (non-monotone)"), fontsize=7.3)
    ax.set_xticks(range(0, 10, 3))
    ax.set_xlabel("calibration bin")
axes[0].set_ylabel("failure rate")
axes[0].legend(frameon=False, fontsize=6.3, loc="upper left")
save(fig, "fig4_lopo_transfer")
print("done")
