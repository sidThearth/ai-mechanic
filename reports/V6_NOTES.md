# Paper v6 notes (1 Jan 2027)

## Question

V4: raw log-mel pool+delta 0.8139 mean AUC calibrated, 0.6724
under random -6..+6 dB test gain; gain-normalised (gn, level
deleted) 0.7594 everywhere. V5: gain augmentation interpolates
(aug3 0.7743/0.7362 calibrated/random) and beats neither end.
V6 tests the remaining middle path named in V5_NOTES: keep the
gn embedding and append absolute level as ONE explicit scalar,
the log-mel grand mean that gn removes, with a controlled weight
w applied after standardisation. In raw, level enters through
all 2*n_mel mean/p95 dimensions, so a gain shift moves a point
along a long diagonal; here level trust is a single tunable
number. w=0 is gn; w=1 gives level the weight of one gn
dimension out of 257 (64 mel) or 513 (128 mel).

Short answer: small weights dominate gn in point estimate at
both ends and dominate v5 augmentation at the robust end, but
nothing is significant after Holm correction at n=16, and raw
still wins calibrated by a wide margin. The explicit scalar is
a better-shaped trade-off than augmentation, not a free lunch.
Surprise: the level scalar alone is worse than chance (0.4610),
unlike RMS level (0.8641, v4). Grand-mean log level is not
loudness; see below.

## Method

Same data, splits and detector as v4/v5: all 18,019 DCASE 2020
Task 2 dev clips, per machine-id OneClassSVM, full train
(384-918 normal clips/id before augmentation), validation =
train-pool[150:200] unaugmented (threshold = 95th percentile of
validation-normal scores), primary test = first 50 normal + 50
anomaly per id, full-test AUC secondary. Feature cache reused
from v4. Weight grid and variants were fixed in
`src/train_v6.py` before running.

Level scalar = mean of the raw pooled mean-block = grand mean of
log-mel frames (`src/logmel.py: level_scalar_from_pooled`,
unit-tested: raw mean block = gn mean block + level exactly, and
the gain transform matches scaled waveforms). Weight is applied
AFTER StandardScaler; applied before, the scaler would erase it.
Variants: gn64+level w in {0.5,1,2,4,8,16}, gn128+level w in
{1,4,8}, level-only, and level-scalar gain augmentation
(replicate train rows shifting only the scalar; scaler fit on
augmented train, as v5) at w2/w4/w8 aug3 and w4 aug6. Baselines
raw64/gn64/aug3_64/raw128/gn128 recomputed paired and reproduce
v5 exactly. Robustness: primary test shifted -12..+12 dB and
random per-clip U(-6,+6) dB with the identical seed-42 draws as
v5; only the scalar shifts, gn columns invariant. Disclosure as
before: same primary test clips as v3/v4/v5, so this is a
same-test comparison. Run: `.venv/bin/python src/train_v6.py`.
Full numbers in `reports/metrics_v6.json`. Tests: 26 passed,
including 3 new level-feature tests.

## Results (mean AUC over 16 machine-ids, primary test)

| Model | 0 dB | Full-test | -6 dB | +6 dB | Random -6..+6 |
|---|---|---|---|---|---|
| raw64 | 0.8139 | 0.8091 | 0.6107 | 0.6920 | 0.6724 |
| aug3_64 (v5) | 0.7743 | 0.7687 | 0.6821 | 0.7695 | 0.7362 |
| gn64 | 0.7594 | 0.7555 | 0.7594 | 0.7594 | 0.7594 |
| gn64_level_w0.5 | 0.7597 | 0.7560 | 0.7576 | 0.7618 | 0.7598 |
| gn64_level_w1 | 0.7612 | 0.7574 | 0.7524 | 0.7683 | 0.7608 |
| gn64_level_w2 | 0.7653 | 0.7623 | 0.7302 | 0.7824 | 0.7568 |
| gn64_level_w4 | 0.7748 | 0.7723 | 0.6657 | 0.7494 | 0.7166 |
| gn64_level_w8 | 0.7835 | 0.7804 | 0.5870 | 0.6791 | 0.6498 |
| gn64_level_w16 | 0.7774 | 0.7744 | 0.5445 | 0.6330 | 0.6127 |
| gn128 | 0.7666 | 0.7613 | 0.7666 | 0.7666 | 0.7666 |
| gn128_level_w1 | 0.7678 | 0.7626 | 0.7632 | 0.7727 | 0.7678 |
| gn128_level_w4 | 0.7807 | 0.7760 | 0.7026 | 0.7978 | 0.7499 |
| gn128_level_w8 | 0.7947 | 0.7913 | 0.6195 | 0.7249 | 0.6839 |
| level_only | 0.4610 | 0.4734 | 0.4779 | 0.5994 | 0.5322 |
| gn64_level_w2_aug3 | 0.7609 | 0.7572 | 0.7505 | 0.7705 | 0.7611 |
| gn64_level_w4_aug3 | 0.7638 | 0.7603 | 0.7297 | 0.7855 | 0.7569 |
| gn64_level_w8_aug3 | 0.7645 | 0.7599 | 0.6882 | 0.7788 | 0.7381 |
| gn64_level_w4_aug6 | 0.7591 | 0.7555 | 0.7444 | 0.7718 | 0.7591 |

Reading the frontier: at w0.5-w2 (64 mel) and w1 (128 mel) the
model sits at or above gn at BOTH ends in point estimate
(gn128_level_w1 0.7678 calibrated and 0.7678 random, vs gn128
0.7666 everywhere; gn64_level_w2_aug3 0.7609/0.7611 vs gn64
0.7594). Augmentation never did that. Against aug3, w2 trades
-0.0089 calibrated for +0.0206 random; w4 matches aug3
calibrated (0.7748 vs 0.7743) but loses random (0.7166 vs
0.7362). So the scalar frontier is better at the robust end and
equal in the middle; raw (0.8139/0.8219 calibrated) is still
untouched at the calibrated end, and w8/w16 show why: pushing
level weight recovers only part of raw's calibrated advantage
(w8 0.7835, w16 falls back to 0.7774) while destroying random-
gain performance faster than raw does. Band-wise level pattern
in raw carries information one scalar cannot.

Decision read: gn64_level_w2 beats gn in expectation at any
calibrated-vs-random belief (point estimates), and beats aug3
if random gain is more likely than about 30% (0.0089 loss vs
0.0206 gain). gn128_level_w1 is the best uncontrolled-gain
model tested so far in point estimate (0.7678 random), a hair
above gn128. Positive shifts still help small-w models
(w2: +6 dB 0.7824 vs -6 dB 0.7302), same asymmetry as v5:
anomalies tend to sit on the loud side of normal in this
statistic, so turning everything up separates, turning down
collides.

## The level scalar alone is worse than chance

level_only mean AUC 0.4610 (full-test 0.4734), below 0.5 on
12/16 ids, slider_00 0.170. Contrast RMS features 0.8641 (v4).
Grand-mean log-mel level is a geometric-mean energy dominated
by quiet bands and the noise floor, not loudness (log of mean
energy). Anomalous clips are not systematically higher in this
statistic, and a one-class model on it scores many anomalies as
more normal than normals. Yet conditional on spectral shape
(gn embedding), level deviation still adds calibrated AUC
(w8 +0.0241 over gn64). Two lessons for the paper: (1) "level"
is not one thing, the statistic choice matters as much as the
weight; (2) raw's advantage is not explained by this scalar.
An RMS-like scalar (log mean mel energy) appended to gn is the
obvious untested variant and is now the top v7 candidate,
with the caveat that RMS was the brittle shortcut in v3/v4.

## Significance (paired per machine-id, n=16, Holm within family)

Family = all 18 other models per baseline, so correction is
conservative. Vs gn64 at 0 dB: no level variant is significant
(w8 +0.0241, 10/15 wins, Holm p 0.94; gn128_level_w8 +0.0353,
Holm p 0.26); level_only is significantly worse (p 0.001).
Vs gn64 under random gain: w8/w16 and gn128_level_w8 are
significantly worse (Holm p <= 0.04); small-w variants are
indistinguishable from gn (p 1.0). Vs aug3 under random gain:
small-w variants win 12-14/16 ids (+0.021 to +0.032) but Holm
p 0.22; w8/w16 significantly worse. Vs raw64 calibrated: every
level variant except gn128_level_w8 is significantly worse
(Holm p <= 0.05); under random gain every small/mid-w variant
is significantly better than raw (Holm p <= 0.013). Honest
summary: directionally consistent, underpowered at n=16 to
prove the small-w dominance; the paper must say so.

## False-alarm rate under gain shift (primary test normals)

| Model | 0 dB | -6 dB | +6 dB | Random |
|---|---|---|---|---|
| raw64 | 0.085 | 0.932 | 0.998 | 0.551 |
| aug3_64 | 0.089 | 0.576 | 0.870 | 0.266 |
| gn64 | 0.091 | 0.091 | 0.091 | 0.091 |
| gn64_level_w1 | 0.090 | 0.118 | 0.118 | 0.094 |
| gn64_level_w2 | 0.090 | 0.244 | 0.295 | 0.139 |
| gn64_level_w2_aug3 | 0.090 | 0.120 | 0.116 | 0.096 |
| gn128_level_w1 | 0.080 | 0.098 | 0.092 | 0.083 |
| gn64_level_w4 | 0.090 | 0.680 | 0.880 | 0.335 |

Threshold behaviour is where the scalar clearly beats
augmentation: w1 and w2_aug3 keep false alarms near nominal at
+/-6 dB, where aug3 alarms on 58-87% of normal clips. A
deployment that must hold a fixed threshold under gain drift
should prefer small-w explicit level over both raw and aug3.

## Ablations

- Level-scalar augmentation (aug3 on the scalar only) flattens
  the weight trade-off as expected: w4_aug3 0.7638/0.7569 vs
  w4 0.7748/0.7166; w2_aug3 is the best 64-mel robust point
  (0.7609/0.7611, FAR near nominal). w4_aug6 collapses to gn
  (0.7591/0.7591), same wide-tolerance lesson as v5.
- 128 mel shifts the frontier up at every weight (w1 dominates
  gn128 both ends; w8 0.7947 calibrated is the closest any
  robust-ish model gets to raw128 0.8219, at random 0.6839).
- Weight beyond w8 hurts even calibrated AUC (w16 < w8):
  over-trusting a weak scalar crowds out shape information in
  the RBF kernel.

## What this does and does not show

- Does show: isolating level as one weighted scalar gives a
  strictly better-shaped calibrated-vs-robust frontier than
  gain augmentation in this setup, dominates gn in point
  estimate at small weights, and fixes threshold false-alarm
  collapse at far lower cost than augmentation. It also shows
  the grand-mean log level scalar is not loudness and is
  useless alone.
- Does not show: significance after Holm at n=16, a model
  beating raw calibrated, competitiveness with published DCASE
  Task 2 systems, or deployment readiness. No acceptance
  claim. Same primary test as v3/v4/v5, mitigated by full-test
  agreement (within 0.006 AUC throughout).
- Next options: (1) RMS-like level scalar (log mean energy)
  appended to gn, weight sweep, same protocol; (2) related
  work full reads (list started in reports/RELATED_WORK.md);
  (3) arXiv endorser search; (4) LaTeX draft; (5) blind
  human-vs-model listening, Rohith's differentiator. Note:
  v5/v6 updates are kept private from Rohith for now per
  Siddharth, 1 Jan 2027.

Figures: `reports/figures/models_v6.png`,
`reports/figures/gain_robustness_v6.png`,
`reports/figures/level_weight_v6.png`.
Dashboard handoff payload: `reports/dashboard_v6.json`
(`src/make_dashboard_v6.py`).
