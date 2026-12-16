#!/usr/bin/env python3
"""Emit camera-ready tables T2/T3 (LaTeX) and figure F1 from paper/camera-ready/numbers.json.
Run from repo root AFTER scripts/camera_ready_numbers.py:
    python scripts/camera_ready_tables.py
Writes paper/camera-ready/tables_generated.tex and paper/figures/fig1_protocols.{pdf,png}.
No number is typed by hand here; everything is formatted from numbers.json (plan rule R1)."""
import json
N = json.load(open("paper/camera-ready/numbers.json"))
C = N["terminated_cells"]
POL = [("openvla_libero", "OpenVLA"), ("pi05_libero", r"\pifive"), ("groot_n15_libero", "GR00T N1.5")]
SUI = [("libero_spatial", "Spatial"), ("libero_object", "Object"), ("libero_goal", "Goal"), ("libero_10", "Long")]
f3 = lambda x: f"{x:.3f}"
f2 = lambda x: f"{x:.2f}"
sg = lambda x: ("$+$" if x >= 0 else "$-$") + f"{abs(x):.3f}"
import math
FLOOR = N["meta"]["p_floor"]
def pfmt(p):
    return "$<$0.001" if p <= FLOOR + 1e-12 else f"{p:.3f}"
def hfmt(d):
    """Holm-adjusted p. If the raw p sits at the bootstrap floor, the adjusted value is an upper bound."""
    if d["holm_p"] >= 1: return "1.000"
    if d["p"] <= FLOOR + 1e-12: return f"$<${math.ceil(d['holm_p']*1000 - 1e-9)/1000:.3f}"
    return f"{d['holm_p']:.3f}"

# ---------------- T2: terminated protocol, per cell ----------------
L = []
L += [r"\begin{table*}[t]",
      r"\caption{Terminated protocol: AUROC for separating failures from successes, per policy and suite. "
      r"\emph{Duration} scores an episode by its length alone. \led{} is the two-pass judge; VLM is "
      r"Qwen3-VL-8B and VLM-2 is Qwen2.5-VL-7B, same prompt and readout. $\Delta$ is \led{} minus VLM on identical "
      r"episodes, with a 95\% interval and two-sided $p$ from a task-clustered paired bootstrap (2{,}000 resamples); "
      r"$p_{\mathrm{H}}$ is Holm-adjusted over the 11 cells, and bold marks $p_{\mathrm{H}}<0.05$. A $p$ below the bootstrap's resolution of 1/2{,}000 is shown as "
      r"$<$0.001 and enters the adjustment as 0.0005, so its adjusted value is an upper bound. AUPRC is area under the "
      r"precision-recall curve, to be read against the failure rate. Every value in the \led, VLM and VLM-2 columns is "
      r"confounded with episode length (Section~\ref{sec:leak}). \pifive{} on the object suite has two failures and is not tested.}",
      r"\label{tab:terminated}", r"\small", r"\setlength{\tabcolsep}{4pt}",
      r"\begin{tabular}{llrrcccccccccc}", r"\toprule",
      r" & & & & & \multicolumn{3}{c}{AUROC} & \multicolumn{4}{c}{\led{} $-$ VLM} & \multicolumn{2}{c}{AUPRC} \\",
      r"\cmidrule(lr){6-8}\cmidrule(lr){9-12}\cmidrule(lr){13-14}",
      r"Policy & Suite & Eps & Fail. & Duration & \led & VLM & VLM-2 & $\Delta$ & 95\% interval & $p$ & $p_{\mathrm{H}}$ & \led & VLM \\",
      r"\midrule"]
for pi, (pk, pn) in enumerate(POL):
    first = True
    for sk, sn in SUI:
        c = C[f"{pk}/{sk}"]
        if c["auroc_led_2p"] is None: continue
        d = c["paired_led2p_minus_vlm"]
        ph = d["holm_p"]; phs = hfmt(d)
        row = [pn if first else "", sn, str(c["n"]), f'{c["fail"]} ({100*c["fail_rate"]:.1f}\\%)', f3(c["auroc_duration"]),
               f3(c["auroc_led_2p"]), f3(c["auroc_vlm"]), f3(c["auroc_vlm2"]), sg(d["observed"]),
               f'[{sg(d["ci"][0])},\\,{sg(d["ci"][1])}]', pfmt(d["p"]), phs, f2(c["auprc_led_2p"]), f2(c["auprc_vlm"])]
        if ph < 0.05: row[8] = r"\textbf{" + row[8] + "}"
        L.append(" & ".join(row) + r" \\"); first = False
    if pi < len(POL) - 1: L.append(r"\midrule")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]

# ---------------- T3: run-to-cap, three cells ----------------
B = [("OpenVLA", "Spatial", N["rtc_openvla"]["libero_spatial"], C["openvla_libero/libero_spatial"]),
     ("OpenVLA", "Goal", N["rtc_openvla"]["libero_goal"], C["openvla_libero/libero_goal"]),
     (r"\pifive", "Goal", N["rtc_pi05_goal"], C["pi05_libero/libero_goal"])]
def row(label, fn): return label + " & " + " & ".join(fn(b, c) for _, _, b, c in B) + r" \\"
T = [r"\begin{table}[t]",
     r"\caption{Run-to-cap protocol: every episode runs to the step limit, so duration is uninformative. AUROC for "
     r"separating failures from successes (success: predicate true at any step). \led{} is the two-pass judge: \emph{full} scores the whole episode and \emph{prefix} its first 100 frames. \emph{Pixel change} "
     r"is the negated mean absolute difference between video frames, scored like \led{} (less change = more "
     r"failure-like). $\Delta$ is the AUROC of full-episode \led{} minus that of the VLM; interval and $p$ as in Table~\ref{tab:terminated}; $p_{\mathrm{H}}$ is Holm-adjusted over the "
     r"three cells. AUPRC is to be read against the failure rate. The last two rows repeat the terminated values for the same policy and suite from "
     r"Table~\ref{tab:terminated}; those episodes use different seeds.}",
     r"\label{tab:rtc}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
     " & " + " & ".join(p for p, _, _, _ in B) + r" \\",
     " & " + " & ".join(s for _, s, _, _ in B) + r" \\", r"\midrule",
     row("Episodes", lambda b, c: f'{b["n"]:,}'.replace(",", "{,}")),
     row("Failures", lambda b, c: f'{b["fail"]} ({100*b["fail_rate"]:.1f}\\%)'),
     row("Step limit", lambda b, c: str(b["n_steps_max"])),
     r"\midrule",
     row("Duration", lambda b, c: f3(b["auroc_duration"])),
     row(r"\led, full", lambda b, c: f3(b["auroc_led_full"])),
     row(r"\led, prefix", lambda b, c: f3(b["auroc_led_k20"])),
     row("Pixel change", lambda b, c: f3(b["auroc_framediff_global"])),
     row("VLM", lambda b, c: f3(b["auroc_vlm"])),
     r"\midrule",
     row(r"$\Delta$ AUROC: \led{} $-$ VLM", lambda b, c: sg(b["paired_ledfull_minus_vlm"]["observed"])),
     row(r"95\% interval", lambda b, c: f'[{sg(b["paired_ledfull_minus_vlm"]["ci"][0])},\\,{sg(b["paired_ledfull_minus_vlm"]["ci"][1])}]'),
     row(r"$p$ ($p_{\mathrm{H}}$)", lambda b, c: f'{pfmt(b["paired_ledfull_minus_vlm"]["p"])} ({hfmt(b["paired_ledfull_minus_vlm"])})'),
     r"\midrule",
     row(r"AUPRC, \led{} full", lambda b, c: f3(b["auprc_led_full"])),
     row("AUPRC, VLM", lambda b, c: f3(b["auprc_vlm"])),
     r"\midrule",
     row(r"\led, terminated", lambda b, c: f3(c["auroc_led_2p"])),
     row("VLM, terminated", lambda b, c: f3(c["auroc_vlm"])),
     r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
open("paper/camera-ready/tables_generated.tex", "w").write(
    "% GENERATED by scripts/camera_ready_tables.py from numbers.json. Do not edit by hand.\n" + "\n".join(L) + "\n" + "\n".join(T))
print("wrote paper/camera-ready/tables_generated.tex")

# ---------------- F1: terminated vs run-to-cap, per judge ----------------
import os; os.makedirs("paper/figures", exist_ok=True)
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8, "font.family": "serif", "pdf.fonttype": 42, "ps.fonttype": 42})
fig, ax = plt.subplots(1, 3, figsize=(6.9, 2.15), sharey=True)
names = ["OpenVLA, spatial", "OpenVLA, goal", r"$\pi_{0.5}$, goal"]
for a, (_, _, b, c), nm in zip(ax, B, names):
    series = [("Duration", c["auroc_duration"], b["auroc_duration"], "0.55", ":", "s"),
              ("LED", c["auroc_led_2p"], b["auroc_led_full"], "#b2182b", "-", "o"),
              ("VLM", c["auroc_vlm"], b["auroc_vlm"], "#2166ac", "--", "^")]
    def spread(vals, gap=0.062):
        """Label positions: same order as the values, pushed apart so text never overlaps."""
        order = sorted(range(len(vals)), key=lambda i: vals[i]); pos = list(vals)
        for j in range(1, len(order)):
            lo, hi = order[j-1], order[j]
            if pos[hi] - pos[lo] < gap: pos[hi] = pos[lo] + gap
        return pos
    l0, l1 = spread([t[1] for t in series]), spread([t[2] for t in series])
    for (lab, y0, y1, col, ls, mk), p0, p1 in zip(series, l0, l1):
        a.plot([0, 1], [y0, y1], color=col, ls=ls, marker=mk, ms=4, lw=1.4, label=lab)
        a.text(-0.07, p0, f"{y0:.3f}", ha="right", va="center", color=col, fontsize=7)
        a.text(1.07, p1, f"{y1:.3f}", ha="left", va="center", color=col, fontsize=7)
    a.axhline(0.5, color="0.8", lw=0.8, zorder=0)
    a.set_xlim(-0.55, 1.55); a.set_ylim(0.2, 1.06); a.set_xticks([0, 1]); a.set_xticklabels(["terminated", "run-to-cap"])
    a.set_title(f'{nm}\n(failures: {c["fail"]} of {c["n"]}; {b["fail"]} of {b["n"]:,})', fontsize=8)
    for sp in ("top", "right"): a.spines[sp].set_visible(False)
ax[0].set_ylabel("AUROC (0.5 = chance)")
ax[2].legend(frameon=False, loc="lower left", fontsize=7, handlelength=2.4)
fig.tight_layout(pad=0.4)
fig.savefig("paper/figures/fig1_protocols.pdf"); fig.savefig("paper/figures/fig1_protocols.png", dpi=220)
print("wrote paper/figures/fig1_protocols.pdf/.png")

# ---------------- T4: out-of-fold recalibration (Section 7) ----------------
CA = N["calibration"]
def crow(label, v, indent=True):
    e, s_ = v["ece"], v["bss"]; ec, sc = v["ece_boot_ci"], v["bss_boot_ci"]
    return (r"\quad " if indent else "") + f"{label} & {e:.3f} [{ec[0]:.3f},\\,{ec[1]:.3f}] & {sg2(s_)} [{sg2(sc[0])},\\,{sg2(sc[1])}] \\\\"
def sg2(x):
    t = f"{abs(x):.2f}"
    return t if t == "0.00" else ("$+$" if x >= 0 else "$-$") + t
tex_int = lambda k: f"{k:,}".replace(",", "{,}")
def head(text, b): return r"\multicolumn{3}{@{}l}{\emph{" + text + f" ({tex_int(b['n'])} episodes, {tex_int(b['fail'])} failures)" + r"}} \\"
ta, ro, rp, rpe = CA["terminated_all_policies"], CA["rtc_openvla_both_suites"], CA["rtc_pi05_goal"], CA["rtc_pi05_goal_episode_folds"]
T4 = [r"\begin{table}[t]",
      r"\caption{Scores recalibrated into failure probabilities by isotonic regression, fitted on some tasks and "
      r"evaluated on others (five folds over whole tasks, 20 fold assignments; in the terminated block a held-out task is "
      r"held out for all four policies at once). \led{} is the two-pass judge. ECE: expected calibration error, ten equal-count bins "
      r"(lower is better). Skill: Brier skill against always predicting the failure rate (0 = no better than the "
      r"failure rate; 1 = perfect). Intervals: 95\%, task-clustered bootstrap. \emph{Prefix} is the first 100 frames. "
      r"The last row repeats the VLM on \pifive{} with random-episode folds, so that every task appears in both the "
      r"fitting and the evaluation part.}",
      r"\label{tab:calib}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}lcc@{}}", r"\toprule",
      r"Score & ECE & Skill \\", r"\midrule",
      head("Terminated, all four policies", ta),
      crow("Duration", ta["duration"]), crow(r"\led", ta["led_2p"]), crow("VLM", ta["vlm"]), crow("VLM-2", ta["vlm2"]),
      r"\midrule", head("Run-to-cap, OpenVLA spatial and goal", ro),
      crow(r"\led", ro["led_full"]), crow(r"\led, prefix", ro["led_prefix"]), crow("Pixel change", ro["pixel_change"]), crow("VLM", ro["vlm"]),
      r"\midrule", head(r"Run-to-cap, \pifive{} goal", rp),
      crow(r"\led", rp["led_full"]), crow(r"\led, prefix", rp["led_prefix"]), crow("Pixel change", rp["pixel_change"]), crow("VLM", rp["vlm"]),
      crow("VLM, tasks shared", rpe["vlm"]),
      r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
open("paper/camera-ready/tables_generated.tex", "a").write("\n" + "\n".join(T4))
print("appended Table 4 (tab:calib)")

# ---------------- Appendix table B1: terminated corpus, extended ----------------
K = N["k20_terminated_v0"]
B1 = [r"\begin{table*}[t]",
      r"\caption{Terminated corpus, per cell. \emph{Two-pass} is \led{} as used throughout; \emph{single-pass} is the variant "
      r"that encodes context and target frames together (Section~\ref{sec:led}). \emph{Prefix} scores only the first 20 "
      r"windows (first 100 frames), using single-pass curves; \emph{Kept} is the share of the cell's episodes long enough to be "
      r"scored that way (no failure is ever dropped), and \emph{Full, kept} is full-episode single-pass \led{} on those same "
      r"episodes. $\rho$ is the Spearman correlation between a judge's failure score and episode length among successful "
      r"episodes only.}",
      r"\label{tab:extended}", r"\small", r"\setlength{\tabcolsep}{5pt}", r"\begin{tabular}{llcccccccc}", r"\toprule",
      r" & & \multicolumn{2}{c}{\led{} AUROC} & \multicolumn{3}{c}{Prefix check (single-pass)} & \multicolumn{2}{c}{$\rho$(score, length)} \\",
      r"\cmidrule(lr){3-4}\cmidrule(lr){5-7}\cmidrule(lr){8-9}",
      r"Policy & Suite & Single-pass & Two-pass & Prefix & Kept & Full, kept & \led & VLM \\", r"\midrule"]
for pi, (pk, pn) in enumerate(POL):
    first = True
    for sk, sn in SUI:
        key = f"{pk}/{sk}"; c = C[key]
        if c["auroc_led_2p"] is None: continue
        k = K[key]; r = c["spearman_score_vs_steps_among_successes"]
        B1.append(" & ".join([pn if first else "", sn, f3(c["auroc_led_v0"]), f3(c["auroc_led_2p"]), f3(k["auroc_led_k20_v0"]),
                              f"{100*k['support']:.0f}\\%", f3(k["auroc_led_full_v0_same_episodes"]), sg2(r["led_2p"]), sg2(r["vlm"])]) + r" \\"); first = False
    if pi < len(POL) - 1: B1.append(r"\midrule")
B1 += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
open("paper/camera-ready/tables_generated.tex", "a").write("\n" + "\n".join(B1))
print("appended appendix Table B1 (tab:extended)")

# ---------------- one file per table for the Overleaf folder ----------------
import os
OV = "paper/camera-ready/overleaf"; os.makedirs(OV + "/figures", exist_ok=True)
HDR = "% GENERATED by scripts/camera_ready_tables.py from numbers.json. Do not edit by hand.\n"
for name, lines in [("tab_terminated.tex", L), ("tab_rtc.tex", T), ("tab_calib.tex", T4), ("tab_extended.tex", B1)]:
    open(f"{OV}/{name}", "w").write(HDR + "\n".join(lines))
fig.savefig(OV + "/figures/fig1_protocols.pdf")
print("wrote", OV, "tables and figure")
