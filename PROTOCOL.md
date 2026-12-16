# REFEREE Evaluation Protocol — v0.1 (draft, Jul 2026)

The rules this harness holds itself and everyone it evaluates to. Versioned; changes require a changelog entry. The long-term goal is that "evaluated under REFEREE Protocol v x.y" means something — the MMLU/LMArena dynamic, done deliberately.

## 1. Definitions

- **Episode**: one attempt of one task by one policy checkpoint from a seeded initial state, recorded as (video, action trace, metadata).
- **Ground truth**: the environment's binary success signal (sim), or a human label under §5 (real).
- **Judge**: any function scoring an episode without access to ground truth at scoring time. Judge families: latent (LSS), VLM, generative.
- **Calibration row**: {policy, checkpoint, env, suite, task, seed, judge scores, cost, ground truth}.

## 2. Reporting requirements (what a compliant eval must publish)

1. **N per task and per suite** — no aggregate numbers without per-task breakdown.
2. **Seeds** — full list; fixed before rollouts begin.
3. **Confidence intervals** — Wilson 95% on success rates; bootstrap 95% on AUROC and rank correlations.
4. **Cost ledger** — GPU-seconds and $/1,000 evals per judge, hardware stated.
5. **Failure taxonomy** — every failed episode tagged (grasp / placement / navigation / stall / other).
6. **Exclusions** — any excluded episode listed with reason. Zero silent exclusions.
7. **Checkpoint identity** — exact HF hash or file checksum of the evaluated policy.

## 3. Prohibited moves (the distortions this protocol exists to kill)

- Task selection after seeing results ("we report the 5 tasks that worked").
- Resets or human interventions not counted as failures (interventions = failure unless the eval is explicitly labeled mixed-autonomy, with intervention rate reported).
- Aggregating across suites with different N without weighting disclosure.
- Sped-up video without on-frame disclosure of the factor.
- Comparing against baselines run under different N, seeds, or environment versions.

## 4. Judge validity (rules for us, the referee)

- Every judge publishes its correlation against ground truth (AUROC per suite; Spearman on policy rankings) **before** its scores are used in any public claim.
- Judge scores are never presented as success rates. They are presented as calibrated probabilities with the calibration table version cited.
- Where a judge is weak (e.g., LSS on deformables — hypothesis to test), we say so in the same table that shows where it is strong.
- The referee referees itself in public: correlation failures get published, not buried.

## 5. Real-robot anchoring

- Sim-derived judge calibrations are labeled SIM-CALIBRATED until anchored on real-robot ground truth (partner cells, RoboChallenge/RoboArena overlaps).
- Human success labeling (real video): two independent labelers; disagreement → third label; kappa reported.

## 6. Black-box video evaluation (the demo-audit case)

When scoring third-party video without weights or seeds (e.g., a published demo reel): report LSS distributions against the calibration table, flag provenance as UNCONTROLLED, and never state a success-rate estimate — only anomaly/consistency findings ("N of M clips show surprise signatures consistent with edited or atypical rollouts").

## 7. Versioning

Protocol version pinned in every corpus row and every leaderboard export. Breaking changes bump the major version; new judges or metrics bump the minor.

---
*v0.1 drafted Jul 9, 2026. Review pass due before abstract submission (Jul 18): send to 3 external practitioners (RoboArena/AutoEval authors, LeRobot maintainers, Epoch) per Sprint Playbook Days 6–7.*
