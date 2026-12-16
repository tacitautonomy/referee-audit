# Referee: Auditing and Calibrating Cheap Video Judges of Robot Policies

Data and code for:

> Jagrati Gogia and Monish Kaul. 2027. *Failures Are Boring, Until They Aren't: Auditing
> and Calibrating Cheap Video Judges of Robot Policies.* KDD 2027.
> https://doi.org/10.1145/3862868.3871339

The paper audits two judges of robot-episode video (a training-free judge built on a
frozen video world model, LED, and a VLM judge) on 5,800 simulator-verified LIBERO
episodes from four policies, under two termination protocols: the benchmark's own
(*terminated*: an episode ends when the success predicate first holds) and *run-to-cap*
(every episode runs to the step limit).

## What is here

| Path | Contents |
|---|---|
| `data/per_episode_main.csv` | 4,400 terminated episodes: policy, suite, task, outcome, length, and each judge's score (`led_2p` two-pass LED, `led_v0` single-pass LED, `vlm` Qwen3-VL-8B, `vlm2` Qwen2.5-VL-7B) |
| `data/per_episode_rtc.csv` | 300 OpenVLA run-to-cap episodes: outcome at any step and at the final step, first success step, LED (full episode and first 100 frames), VLM, pixel-change scores |
| `data/per_episode_rtc_pi05.csv` | 1,100 pi0.5 run-to-cap episodes, same fields |
| `data/per_episode_prefix_single_pass.csv`, `data/per_episode_curves_single_pass.jsonl` | archived per-window curves and fixed-prefix scores (single-pass LED, terminated episodes) |
| `data/ablation_raw_scores.csv` | LED configuration check (distance metric, patch aggregation) |
| `data/labels/` | failure labels for 101 episodes and the second annotator's 30-episode subsample |
| `labels/` | the labeling guide (`LABELING-GUIDE.md`) and the original label files |
| `scripts/camera_ready_numbers.py` | recomputes every number in the paper into `paper/camera-ready/numbers.json` |
| `scripts/camera_ready_tables.py` | regenerates the paper's tables and figure from `numbers.json` |
| `paper/camera-ready/numbers.json` | the numbers as published |
| `paper/camera-ready/costs.json` | judge timing and cost, as measured on the scored corpus |
| `referee/`, `configs/`, `PROTOCOL.md` | collection and scoring code, configuration, and the evaluation protocol |
| `results/`, other `scripts/` | tables and scripts from the reviewed version (single-pass LED, terminated protocol only); superseded by `numbers.json` |
| `AUDIT-NOTES.md` | chronology of how the latent judge's readout was chosen |
| `CHANGES_FROM_REVIEW.md` | every value or conclusion that differs from the reviewed version of the paper |

All judge scores follow one convention: higher means more failure-like.

## Regenerating the numbers

```bash
pip install numpy pandas matplotlib
python scripts/camera_ready_numbers.py     # a few minutes; rewrites paper/camera-ready/numbers.json
python scripts/camera_ready_tables.py      # tables (LaTeX) and the figure
```

The first command should leave `numbers.json` unchanged.

## What is not here

Episode videos are not in this repository. Per-episode outcomes and judge scores for all
5,800 episodes are.

Code is released under Apache-2.0 (see `pyproject.toml`).
