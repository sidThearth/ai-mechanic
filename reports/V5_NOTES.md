# Paper v5 notes (31 Dec 2026)

## Question

V4 quantified the deployment trade-off: raw log-mel pool+delta
0.8139 mean AUC with a calibrated microphone, 0.6823 under random
per-clip -6..+6 dB test gain (v4 draws); gain-normalised (gn)
0.7594 at every gain. V4 named the middle path: keep level, but
train with gain augmentation so the detector learns a tolerance
band around the recorded level instead of trusting it exactly
(raw) or deleting it (gn). V5 tests that, across tolerance widths.

Short answer: augmentation interpolates between raw and gn, it does
not beat both. Narrow augmentation (+/-3 dB) keeps part of the
calibrated-level advantage and part of the robustness; wide
augmentation (+/-6 dB or more) is statistically indistinguishable
from deleting level, and slightly worse in point estimate. The
clear win is threshold behaviour: false-alarm rate under gain
shift collapses from near 1.0 (raw) to near nominal (aug6/aug12).

## Method

Same data, splits and detector as v4: all 18,019 DCASE 2020 Task 2
dev clips, per machine-id OneClassSVM, full train (384-918 normal
clips/id before augmentation), validation = train-pool[150:200]
unaugmented (threshold = 95th percentile of validation-normal
scores), primary test = first 50 normal + 50 anomaly per id,
full-test AUC secondary. Feature cache reused from v4.

Augmentation is exact on pooled embeddings
(`src/logmel.py: gain_augment_pooled`, unit-tested against scaled
waveforms in `tests/test_gain_augment.py`): a waveform gain adds
2*ln(g) to the mean and p95 blocks and leaves std/delta invariant,
so each training clip is replicated at a grid of gains with no
waveform work. Variants: aug3 (-3,0,+3 dB, 3x), aug6
(-6,-3,0,+3,+6, 5x), aug6dense (-6..+6 step 2, 7x), aug12
(-12,-6,0,+6,+12, 5x), augrand6 (original + 4 random U(-6,+6)
copies/clip, seed 42), aug6_128 (aug6 at 128 mel), and
aug6_64_scalerorig (scaler fit on unaugmented train only). Except
the ablation, the StandardScaler is fit on the augmented matrix,
as a deployed pipeline would; that inflates mean/p95 variance and
is part of the method. Raw/gn at 64 and 128 mel are recomputed
paired baselines and reproduce v4 exactly (raw64 0.8139, gn64
0.7594, raw128 0.8219, gn128 0.7666).

Robustness: primary test shifted -12,-6,-3,+3,+6,+12 dB and random
per-clip U(-6,+6) dB, analytic transforms, one fixed set of random
draws per machine-id (seed 42) reused for every model. These draws
are not v4's, so raw64 random-gain AUC here is 0.6724 vs v4's
0.6823; within-v5 comparisons are paired on identical shifts.
Disclosure as v4: same primary test clips as v3/v4, so this is a
same-test comparison; augmentation widths were named in v4 before
v5 ran. Run: `.venv/bin/python src/train_v5.py` (needs the v4
feature cache). Full numbers in `reports/metrics_v5.json`.

## Results (mean AUC over 16 machine-ids, primary test)

| Model | 0 dB | Full-test | -6 dB | -3 dB | +3 dB | +6 dB | Random -6..+6 |
|---|---|---|---|---|---|---|---|
| raw64 | 0.8139 | 0.8091 | 0.6107 | 0.7026 | 0.7719 | 0.6920 | 0.6724 |
| aug3_64 | 0.7743 | 0.7687 | 0.6821 | 0.7354 | 0.7978 | 0.7695 | 0.7362 |
| augrand6_64 | 0.7609 | 0.7542 | 0.7171 | 0.7492 | 0.7766 | 0.7863 | 0.7552 |
| aug6_64 | 0.7525 | 0.7460 | 0.7316 | 0.7490 | 0.7637 | 0.7768 | 0.7527 |
| aug6dense_64 | 0.7539 | 0.7472 | 0.7299 | 0.7500 | 0.7659 | 0.7779 | 0.7544 |
| aug12_64 | 0.7425 | 0.7338 | 0.7473 | 0.7456 | 0.7431 | 0.7487 | 0.7425 |
| gn64 | 0.7594 | 0.7555 | 0.7594 | 0.7594 | 0.7594 | 0.7594 | 0.7594 |
| raw128 | 0.8219 | 0.8216 | 0.6107 | 0.7072 | 0.7908 | 0.6980 | 0.6770 |
| aug6_128 | 0.7572 | 0.7525 | 0.7333 | 0.7538 | 0.7688 | 0.7859 | 0.7577 |
| gn128 | 0.7666 | 0.7613 | 0.7666 | 0.7666 | 0.7666 | 0.7666 | 0.7666 |

At +/-12 dB: raw64 0.5406/0.6293, aug6_64 0.6452/0.7215,
aug12_64 0.7330/0.7604, gn64 0.7594. Even training at +/-12 dB
does not beat deleting level at a +/-12 dB shift in point
estimate. Positive shifts are consistently easier than negative
shifts for augmented models (aug6: +6 dB 0.7768 vs -6 dB 0.7316),
despite symmetric training grids.

## Significance (paired per machine-id, n=16, Holm within family)

Calibrated (0 dB) vs raw64: every augmented/gn variant is
significantly worse (aug3 -0.0397, Holm p 0.002; aug6 -0.0615,
p 0.0003; gn64 -0.0545, p 0.005). Vs gn64 at 0 dB: aug3 is
+0.0148 with 13/16 wins but not significant after Holm
(p 0.35); aug6/augrand6/aug6_128 are within 0.007 of gn64,
8-9/16 wins, p 1.0. Under random gain vs raw64: every
augmented/gn variant is significantly better (aug3 +0.0638,
aug6 +0.0804, gn64 +0.0870, gn128 +0.0942; Holm p <= 0.01).
Under random gain vs gn64: aug3 -0.0232 (3/16 wins, Holm
p 0.23), aug6 -0.0067 and augrand6 -0.0042 (p 1.0). No augmented
model beats gn at either end; aug3 is the only one that sits
strictly between raw and gn at both ends.

Decision read: if deployment gain is either calibrated or random
-6..+6 dB, aug3 beats gn in expectation only if calibrated
deployment is more likely than about 61% (0.0148 gain vs 0.0232
loss), and beats raw if random gain is more likely than about
38%. If gain is simply uncontrolled, gn128 (0.7666 everywhere)
remains the best robust model tested; if gain is calibrated,
raw128 (0.8219) remains best. Augmentation is for the middle
belief state, and for thresholds (below).

## False-alarm rate under gain shift (primary test normals,
threshold from unaugmented validation)

| Model | 0 dB | -6 dB | +6 dB | Random |
|---|---|---|---|---|
| raw64 | 0.085 | 0.932 | 0.998 | 0.551 |
| aug3_64 | 0.089 | 0.576 | 0.870 | 0.266 |
| aug6_64 | 0.089 | 0.144 | 0.148 | 0.098 |
| aug12_64 | 0.074 | 0.069 | 0.072 | 0.072 |
| gn64 | 0.091 | 0.091 | 0.091 | 0.091 |

This is where augmentation earns its keep even where AUC ties gn:
a raw detector alarms on essentially every normal clip after a
+6 dB gain change, while aug6 keeps false alarms near the nominal
rate without deleting level from the representation. AUC alone
understates the deployment difference because it is
threshold-free; the paper should report both.

## Ablations

- Dense vs sparse grid at +/-6 dB: negligible (0.7539 vs 0.7525
  calibrated, 0.7544 vs 0.7527 random). Grid density is not the
  lever; width is.
- Random vs grid at +/-6 dB: random copies are slightly better
  calibrated (0.7609 vs 0.7525) and similar under random gain
  (0.7552 vs 0.7527), consistent with continuous coverage of the
  tolerance band beating 5 discrete levels.
- Scaler fit on unaugmented train only: worse calibrated
  (0.7398) and under random gain (0.7464) than scaler-on-augmented
  aug6. The scaler variance inflation is helping, not hurting:
  part of augmentation's effect is down-weighting level blocks,
  and removing that part removes part of the benefit.
- 128 mel: aug6_128 (0.7572/0.7577) does not beat gn128
  (0.7666). The 128-band advantage seen for raw and gn does not
  survive augmentation.

## What this does and does not show

- Does show: gain augmentation is a smooth interpolation between
  trusting level and deleting it, controlled by tolerance width;
  +/-3 dB is the useful middle setting in this setup; +/-6 dB or
  wider effectively discards level information and matches gn
  within noise while fixing threshold false-alarm collapse under
  gain shift. Negative gain shifts hurt more than positive ones.
- Does not show: a model that beats both raw (calibrated) and gn
  (uncontrolled), competitiveness with published DCASE Task 2
  systems, or deployment readiness. No acceptance claim. Same
  primary test as v3/v4, mitigated by full-test agreement
  (within 0.007 AUC throughout).
- Next: explicit calibrated level feature (gn embedding plus one
  level scalar with wide tolerance) as the remaining middle path;
  related work (15 papers); arXiv endorser search; LaTeX draft.
  Blind human-vs-model listening remains the differentiator
  Rohith suggested.

Figures: `reports/figures/models_v5.png`,
`reports/figures/gain_robustness_v5.png`,
`reports/figures/tolerance_width_v5.png`.
Dashboard handoff payload: `reports/dashboard_v5.json`
(`src/make_dashboard_v5.py`).
