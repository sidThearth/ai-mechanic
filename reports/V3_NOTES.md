# Paper v3 notes (30 Dec 2026)

## Question

V2 showed the synthetic-to-real collapse (synthetic AUC 0.946, real
MIMII fan/pump subset 0.689 IsolationForest, 0.795 OneClassSVM) and
named three next steps: frame-level log-mel embeddings, more training
clips and all machine types/ids, and significance statistics. V3 does
all three, and adds a gain-robustness probe after a prototype on the
v2 subset found that 3 RMS level features alone scored 0.884 there.

Disclosure: model variants (rms/time probes, log-mel pool+delta) were
selected from that v2-subset prototype before the expanded v3 data was
downloaded, so v3 is not a pristine held-out confirmation for them.

## Data and protocol

DCASE 2020 Task 2 dev set derived from MIMII (Zenodo 3678171 /
3384388, CC BY-SA 4.0), downloaded as selected contiguous blocks of
the official per-machine zips (`src/download_mimii_v3.py`, CRC32
verified per file). Fan, pump, slider, valve x ids 00/02/04/06
(16 machine-ids), deterministic first-N: per id 150 train normal,
50 validation normal (threshold = 95th percentile of validation
scores), 50 test normal + 50 test anomaly. 4800 clips total.
Per-machine-id models, normal-only training, as in v2. Primary metric
is mean AUC over the 16 machine-ids (DCASE style). Full numbers,
per-id AUCs with bootstrap CIs, and pooled threshold metrics are in
`reports/metrics_v3.json`; test scores in `reports/scores_v3.npz`
(gitignored, regenerable). Run: `.venv/bin/python
src/download_mimii_v3.py` then `.venv/bin/python src/train_v3.py`.

## Results (mean AUC over 16 machine-ids, 95% CI over machine-ids)

| Model | Mean AUC | 95% CI | fan | pump | slider | valve | pooled recall | pooled FAR |
|---|---|---|---|---|---|---|---|---|
| v1 IsolationForest | 0.6539 | [0.578, 0.731] | 0.620 | 0.658 | 0.749 | 0.589 | 0.203 | 0.085 |
| v1 OneClassSVM | 0.7671 | [0.685, 0.844] | 0.790 | 0.765 | 0.786 | 0.727 | 0.426 | 0.081 |
| log-mel pool SVM | 0.7884 | [0.720, 0.858] | 0.754 | 0.833 | 0.856 | 0.711 | 0.383 | 0.058 |
| log-mel pool+delta SVM | 0.7974 | [0.727, 0.868] | 0.747 | 0.842 | 0.877 | 0.724 | 0.432 | 0.066 |
| log-mel frame AE | 0.6840 | [0.602, 0.771] | 0.588 | 0.680 | 0.834 | 0.633 | 0.299 | 0.075 |
| time (9) SVM | 0.8205 | [0.733, 0.898] | 0.904 | 0.718 | 0.809 | 0.851 | 0.552 | 0.058 |
| RMS (3) SVM | 0.8423 | [0.760, 0.916] | 0.928 | 0.695 | 0.875 | 0.871 | 0.672 | 0.061 |
| log-mel pool+time SVM | 0.8095 | [0.746, 0.873] | 0.794 | 0.836 | 0.859 | 0.749 | 0.432 | 0.060 |

Frame AE here is the DCASE-style geometry at reduced scale: 64 mel
bands, 1024/512 frame/hop, 5-frame context (320-d), sklearn MLP
autoencoder (128,32,128), 60 iterations, train frames stride 2, clip
score = mean frame reconstruction MSE. It is the weakest log-mel
variant. That does not indict frame-level models in general: the
published DCASE baseline uses 128 mel bands, roughly 1000 training
clips per id, and proper deep training. At 150 clips/id with a
CPU MLP, frame reconstruction does not beat pooled embeddings.

## Significance (paired per machine-id vs v1 OneClassSVM, n=16)

| Comparison | Mean diff | 95% CI | Wins | Wilcoxon p | Holm p |
|---|---|---|---|---|---|
| v1 IsolationForest | -0.1131 | [-0.154, -0.075] | 0/16 | 0.000031 | 0.00021 |
| log-mel pool SVM | +0.0214 | [-0.017, 0.067] | 9/16 | 0.71 | 0.71 |
| log-mel pool+delta SVM | +0.0303 | [-0.008, 0.075] | 9/16 | 0.27 | 0.55 |
| log-mel frame AE | -0.0831 | [-0.160, -0.005] | 6/16 | 0.074 | 0.22 |
| time SVM | +0.0534 | [-0.006, 0.107] | 13/16 | 0.029 | 0.17 |
| RMS SVM | +0.0753 | [+0.002, 0.142] | 13/16 | 0.034 | 0.17 |
| log-mel pool+time SVM | +0.0425 | [+0.010, 0.080] | 12/16 | 0.051 | 0.20 |

Honest read: with 16 machine-ids, only the IsolationForest deficit
survives Holm correction. The log-mel, time, and RMS improvements are
consistent in sign (9-13 wins of 16) but not individually significant
after correction. The paper must say this, not claim a proven win.

## Learning curve (OneClassSVM, mean AUC, train clips per id)

| Features | 50 | 100 | 150 |
|---|---|---|---|
| v1 | 0.7520 | 0.7649 | 0.7671 |
| log-mel pool | 0.7468 | 0.7781 | 0.7884 |
| RMS | 0.8275 | 0.8450 | 0.8423 |

Log-mel pooling is still improving at 150 clips/id, which supports
trying the full ~900-1000 train clips/id next. RMS saturates by 100,
as expected for a 3-d level statistic.

## The level shortcut and gain robustness

Three RMS features (frame-RMS mean/std/p95) beat every spectral model:
0.8423 mean AUC, fan 0.928 and valve 0.871, but pump only 0.695.
Normal-clip RMS is extremely tight per machine-id in this dataset
(e.g. fan_02 train RMS std about 0.4% of its mean in v2), while
anomaly clips vary far more, so a one-class model in RMS space flags
almost any level deviation. Some of that is real fault energy, but
absolute level is exactly what changes when a microphone, gain, or
mounting changes in deployment. The synthetic benchmark was
RMS-normalised by design, so this shortcut could not appear there;
it is a second synthetic-to-real failure mode, in the opposite
direction: real data makes a brittle feature look great.

Gain probe: test clips scaled by a fixed gain the training clips
never had (exact analytic feature transforms, unit-tested against
waveform scaling), mean AUC over 16 ids:

| Model | 0 dB | -6 dB | -3 dB | +3 dB | +6 dB | random -6..+6 dB |
|---|---|---|---|---|---|---|
| RMS SVM | 0.8423 | 0.4753 | 0.3847 | 0.4847 | 0.5000 | 0.5328 |
| time SVM | 0.8205 | 0.4415 | 0.3402 | 0.5474 | 0.5000 | 0.5114 |
| log-mel pool SVM | 0.7884 | 0.5780 | 0.6676 | 0.7489 | 0.6717 | 0.6337 |
| v1 SVM | 0.7671 | 0.4402 | 0.5144 | 0.6636 | 0.6225 | 0.5425 |

RMS/time collapse to chance (0.5000 at +6 dB is RBF score saturation:
every test clip is far from the normal support, so scores tie).
Log-mel pooling degrades least but still loses 0.04-0.21 AUC, because
pooled log-mel mean/p95 carry absolute level too. A gain-normalised
representation (per-clip level removal before pooling) is the obvious
next experiment, with the expected cost that genuine fault-energy
cues are also removed.

## Per-machine-id AUC (selected models)

| machine-id | v1 IF | v1 SVM | log-mel pool+delta SVM | frame AE | RMS SVM |
|---|---|---|---|---|---|
| fan_00 | 0.636 | 0.688 | 0.669 | 0.472 | 0.912 |
| fan_02 | 0.692 | 0.790 | 0.703 | 0.716 | 0.928 |
| fan_04 | 0.409 | 0.703 | 0.678 | 0.428 | 0.872 |
| fan_06 | 0.744 | 0.978 | 0.936 | 0.737 | 1.000 |
| pump_00 | 0.804 | 0.938 | 0.963 | 0.696 | 0.984 |
| pump_02 | 0.647 | 0.771 | 0.850 | 0.442 | 0.628 |
| pump_04 | 0.626 | 0.790 | 0.878 | 0.980 | 0.535 |
| pump_06 | 0.554 | 0.562 | 0.678 | 0.603 | 0.635 |
| slider_00 | 0.967 | 0.998 | 0.972 | 0.933 | 1.000 |
| slider_02 | 0.778 | 0.809 | 0.862 | 0.840 | 0.950 |
| slider_04 | 0.863 | 0.944 | 1.000 | 0.981 | 0.933 |
| slider_06 | 0.387 | 0.393 | 0.674 | 0.582 | 0.617 |
| valve_00 | 0.754 | 0.943 | 0.963 | 0.700 | 0.981 |
| valve_02 | 0.574 | 0.637 | 0.613 | 0.664 | 0.961 |
| valve_04 | 0.587 | 0.743 | 0.798 | 0.607 | 0.921 |
| valve_06 | 0.440 | 0.586 | 0.522 | 0.564 | 0.619 |

Between-id variance is the dominant uncertainty (slider_06 and
valve_06 are hard for every model; several ids are near ceiling).
This is why CIs bootstrap over machine-ids, not clips.

## What this does and does not show

- Does show: pooled log-mel embeddings are a better real-data
  representation than v1 clip features at this scale in point
  estimate (+0.030 AUC), frame AE at CPU scale is not, more normal
  training clips help log-mel, and absolute-level features are a
  high-AUC but gain-brittle shortcut.
- Does not show: statistical significance of the improvements after
  correction, competitiveness with published DCASE Task 2 systems
  (which report higher AUCs with far more training data and deep
  models), or deployment readiness. No acceptance claim.
- Next: gain-normalised log-mel pooling, full train set per id
  (~900-1000 clips), 128 mel bands, related work (15 papers),
  arXiv endorser search, LaTeX draft. Blind human-vs-model listening
  remains the differentiator Rohith suggested.

Figures: `reports/figures/models_v3.png`,
`reports/figures/learning_curve_v3.png`,
`reports/figures/gain_robustness_v3.png`.
Dashboard handoff payload: `reports/dashboard_v3.json`
(`src/make_dashboard_v3.py`).
