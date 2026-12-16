# Failure Labeling Guide (78-video pass, Jul 23)

Sheet columns:
video | policy | instruction | integrity_ok (Y/N) | primary_label | secondary_label (optional) | note (free text, short)

Rule: primary_label = the FIRST decisive thing that doomed the episode, not the last thing
you saw. One label; use secondary only when two modes genuinely co-occur.

## The label set (8 + escape hatch)

1. WANDER — arm moves without task-directed purpose; drifts, hovers, repeats aimless motions.
   (OpenVLA's signature. Decision-and-execution both absent.)
2. FUMBLE — correct object, correct intent, grasp/manipulation fails: slips, misgrips,
   drops during transport. (Execution fault. AC-channel territory.)
3. NEAR-MISS — task essentially performed but end-state misses the predicate: placed on the
   rim, centimeter off, unstable final pose. (Execution fault, finest grain.)
4. WRONG-TARGET — competent motion applied to the wrong object or wrong goal; instruction
   misunderstood or ignored. (Decision fault. GR00T-goal prediction. The language channel.)
5. INCOMPLETE-SEQUENCE — multi-step task: some sub-goals done, later ones never attempted or
   abandoned; clock expires mid-plan. (Long-horizon signature; decision-level stall.)
6. STUCK — arm physically jammed/wedged against object or fixture; motion effectively halts
   under contact. (Execution fault, mechanical flavor.)
7. COLLATERAL — task-relevant OR unrelated objects knocked over, displaced, dropped such
   that success becomes impossible. (The "eventful catastrophic" phenotype; rare, precious.)
8. OVERRUN — task visually completed, then robot keeps manipulating and un-does or
   invalidates it. (Post-completion overrun; chunked-policy hazard; seen 2x in pi05 v1.)

ESCAPE: OTHER + mandatory note. If you use OTHER more than ~5 times, tell Claude — the
taxonomy needs a ninth member, not forced fits.

## Integrity column
integrity_ok = N ONLY if the video appears to SUCCEED while labeled failure (strict-predicate
suspects) — these become the "looks-like-success" tally, reported separately. Do not use a
phenotype label for them; note "predicate-strict?" instead.

## Mapping (for the paper, automatic later — you don't need to think about this while watching)
Execution channel: FUMBLE, NEAR-MISS, STUCK, COLLATERAL (partly)
Decision channel:  WRONG-TARGET, INCOMPLETE-SEQUENCE, OVERRUN (partly), WANDER (degenerate)
This mapping feeds the three-channel judge-stack argument (A10) and the phenotype table.

## Watching tips
- 80fps pi05 clips: watch at 0.5x or scrub; the decisive moment is usually mid-clip.
- Label the CAUSE: a drop after a bad grasp is FUMBLE, not COLLATERAL.
- GR00T-goal set: prediction under test = WRONG-TARGET dominant. Count honestly; the
  case-study box lives or dies by your tally, and either verdict is publishable.
- Expected pi05 mix from your first 12: FUMBLE + NEAR-MISS heavy, zero WANDER. Deviations
  from that expectation are the interesting rows.
