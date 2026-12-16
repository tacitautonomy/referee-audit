# Audit Notes (Release Version)

The paper's Section 4.2 references the released audit notes. This file is that record:
the complete chronology of hypothesis registration, revision, and retraction for the
judges evaluated in the paper. Dates are 2026. This is a sanitized export of the working
lab log; scientific content is complete, project-management content is omitted.

## Chronology

**Jul 12 — Protocol frozen before data.** Random seeds derived from a single base seed
fixed before any rollouts. Pre-registered LED readout: episode score = MAXIMUM of the
windowed latent prediction-error curve, under the hypothesis that failures look
surprising (eventfulness spikes).

**Jul 14 — Pre-registration fails; scalar revised under a select/validate split.** The
pre-registered max scored 0.563 AUROC on the selection suite (OpenVLA, LIBERO-spatial;
the only policy collected at that point). Revised scalar: NEGATIVE MEAN of the curve
(low event density signals failure). Derived strictly on that one suite; evaluated
untouched on the three held-out suites: goal 0.916, object 0.971, long-horizon 0.787.
The scalar never changed again; all later policies and suites are additional held-out
tests.

**Jul 15 — VLM judge design revision.** Verbalized confidence (v1 prompt) was degenerate
(constant output regardless of episode). Replaced by one-token YES/NO with probability
read from token logits (v2). Disclosed in paper Section 4.3.

**Jul 17 — Pre-registered prediction before scoring the strongest policy.** Registered in
advance of computing scores on the pi-0.5 corpus: the inverted-density readout would
degrade on a strong policy (predicted 0.5 to 0.65 AUROC), with a commitment to publish
the prediction and outcome regardless.

**Jul 17 — Interim finding (later retracted).** An apparent polarity inversion on the
strongest-policy slice (AUROC 0.135 under one readout, 0.865 sign-flipped) was recorded
as a headline interim result.

**Jul 21 — RETRACTION and post-mortem.** A consistent-scalar audit found two stacked
errors: (1) the corpus mixed scalars (newly scored rows carried the pre-registered max
while earlier rows carried the revised negative mean), and (2) a polarity misread (0.135
under max means failures had LOWER peak surprise, i.e., the boring direction; the
"eventful polarity" narration was an interpretive flip never present in the data). Every
episode was re-scored under the single final scalar. Corrected finding, reported in the
paper: one polarity, 0.78 to 0.97 AUROC in every measurable cell, no sign reversal. The
video-level phenotype prediction of Jul 17 (eventful near-misses at the frontier) was
correct; the phenotype-to-latent-polarity inference was wrong.

**Jul 22 — Full-corpus recomputation; a fusion claim withdrawn.** All headline tables
recomputed on the complete 4,400-episode corpus. The earlier claim that a validated
fusion "never trails the best single judge" was falsified for the parameter-free
rank-average fusion (it trails LED in five of eight non-long-horizon cells, worst by
0.095) and is withdrawn; the paper reports both fusion instruments' full records.

**Jul 24 — Cost correction.** Compute prices had been computed at the wrong GPU list rate
($1.49/hr, an 80GB A100 rate fossilized at provisioning; the actual hardware was a 40GB
A100 at $0.89/hr). All per-episode costs were overstated by 1.67x. Corrected throughout;
wall-clock measurements unchanged.

**Jul 25 — Monotonicity wording corrected pre-submission.** The full-corpus pooled LED
decile export showed one inversion in the low-risk region (adjacent bins at 8.0% and
4.8% observed failure); an earlier log line describing the pooled deciles as "monotone"
was a transcription misread. Abstract and body wording corrected before submission;
the inversion is disclosed in Section 6.2 and attributed to cross-policy score pooling
(per-policy bins are monotone). Verified by two independent implementations producing
identical bins, with total failure mass reconciling exactly to the corpus count (1,069).

**Jul 25 — Zero-shot phenotype spot check.** Sampled zero-shot episodes hand-reviewed:
wander phenotype in its cross-embodiment form (end-effector rotates away from the task
scene; systematic non-task-directed motion). Recorded in Section 7.

## Labeling provenance
101 failure episodes formally labeled by a single annotator (43 + 58 across two
policies), preceded by 12 exploratory labels used to fix the taxonomy before formal
labeling began. The taxonomy and all labels are released with the corpus.

## Reading note
Nothing in this record was discovered by an external party; every correction was
produced by the protocol's own consistency checks (held-out validation, consistent-scalar
audits, full-power replication, release-artifact verification). That is the property the
paper argues evaluation infrastructure should have.

---

**Addendum, December 2026 (published version).** The published paper reports the latent
judge with a two-pass encoder (context frames encoded alone) and evaluates both judges
under two termination protocols; see the README. One value above does not match the
recomputation from the archived per-window curves: the maximum-of-curve readout scores
0.41 AUROC on the selection suite (OpenVLA, spatial), not 0.563 (the same recomputation
gives 0.563 on the object suite). The published paper uses 0.41. All published numbers
are regenerated by `scripts/camera_ready_numbers.py` from the files under `data/`.
