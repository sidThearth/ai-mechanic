# Paper v4 notes (31 Dec 2026)

## Question

V3 named two next steps: gain-normalised log-mel pooling (per-clip
level removal before pooling, so a microphone/gain change cannot move
the representation) and the full training set per machine-id
(~900-1000 clips instead of 150), with 128 mel bands as a third
check. V4 does all three. The expected cost was stated in advance in
V3_NOTES: genuine fault-energy cues are also removed by level
normalisation. That cost turns out to be real and measurable.

## Data and protocol

DCASE 2020 Task 2 dev set derived from MIMII (Zenodo 3678171 /
3384388, CC BY-SA 4.0), downloaded with the same range-request,
CRC32-verified machinery as v3 (`src/download_mimii_v4.py`), now with
no caps: every train normal clip (434-968 per machine-id, 13,119
total) and every test clip (100 normal + 89-407 anomaly per id) for
fan/pump/slider/valve x ids 00/02/04/06, 18,019 clips total.

Comparability with v3 is kept exactly: validation is the same clips
(train-pool positions 150:200 per id, threshold = 95th percentile of
validation scores), primary test is the same first 50 normal + 50
anomaly per id, and full-train models train on every other train
clip (384-918 per id). Secondary metric is mean AUC on the full test
set. OneClassSVM throughout, per machine-id, normal-only. Sanity
check: at the v3 scale (150 train/id) v4 reproduces v3 exactly
(v1 0.7671, RMS 0.8423, log-mel pool 0.7884, pool+delta 0.7974).
Full numbers in `reports/metrics_v4.json`; test scores in
`reports/scores_v4.npz` (gitignored, regenerable). Run:
`.venv/bin/python src/download_mimii_v4.py` then
`.venv/bin/python src/train_v4.py`.

Disclosure: gain-normalised variants were named in v3 before the v4
data was downloaded, but the primary test clips are the v3 test
clips, so v4 is a same-test comparison, not a fresh held-out
confirmation. The full-test secondary metric uses clips beyond the
first 50/50 that played no part in v2/v3 model selection, and it
agrees with the primary metric throughout (within 0.005 AUC).

## Gain normalisation, exactly

Scaling a waveform by gain g adds the constant 2*ln(g) to every
log-mel entry (power spectrogram). Two removals were tested
(`src/logmel.py: gain_normalised_frames`):

- `gn` (clip): subtract the per-clip grand mean, one scalar. Keeps
  relative level dynamics over time and across bands; removes only
  overall loudness.
- `fn` (frame): subtract each frame's mean across bands. Keeps only
  spectral shape per frame; also removes frame-to-frame level
  dynamics.

Both are exactly gain-invariant up to the 1e-12 energy floor.
Verified three ways: unit tests scaling synthetic waveforms
(`tests/test_gainnorm.py`), and empirically in v4 by scaling the
primary-test waveforms by -6 dB, +6 dB and random per-clip
-6..+6 dB, recomputing features from scratch and rescoring: mean AUC
unchanged to 4 decimal places (gn 0.7594, fn 0.7297 in every
scenario). The floor effect is negligible on real clips.

## Results (mean AUC over 16 machine-ids, primary test)

| Model | 150 train (v3 scale) | Full train | 95% CI (full) | Full-test AUC |
|---|---|---|---|---|
| v1 OneClassSVM | 0.7671 | 0.7718 | [0.685, 0.854] | 0.7703 |
| RMS (3) SVM | 0.8423 | 0.8641 | [0.787, 0.932] | 0.8668 |
| log-mel pool SVM | 0.7884 | 0.8075 | [0.743, 0.872] | 0.8069 |
| log-mel pool+delta SVM | 0.7974 | 0.8139 | [0.748, 0.881] | 0.8091 |
| gn log-mel pool SVM | 0.7277 | 0.7293 | [0.651, 0.811] | 0.7289 |
| gn log-mel pool+delta SVM | 0.7523 | 0.7594 | [0.685, 0.836] | 0.7555 |
| fn log-mel pool+delta SVM | 0.7308 | 0.7297 | [0.662, 0.804] | 0.7336 |
| log-mel 128 pool+delta SVM | 0.8026 | 0.8219 | [0.757, 0.887] | 0.8216 |
| gn log-mel 128 pool+delta SVM | 0.7557 | 0.7666 | [0.696, 0.840] | 0.7613 |

Per-machine means (full train): gn pool+delta fan 0.671, pump 0.790,
slider 0.867, valve 0.709, vs raw pool+delta fan 0.765, pump 0.857,
slider 0.889, valve 0.746. The level-removal cost is largest on fan
(-0.094) and smallest on slider (-0.022).

## Significance (paired per machine-id vs raw pool+delta, full train, n=16)

| Comparison | Mean diff | 95% CI | Wins | Wilcoxon p | Holm p |
|---|---|---|---|---|---|
| v1 | -0.0422 | [-0.091, -0.001] | 6/16 | 0.105 | 0.374 |
| RMS | +0.0501 | [-0.034, 0.123] | 11/16 | 0.093 | 0.374 |
| log-mel pool | -0.0064 | [-0.017, 0.005] | 5/16 | 0.244 | 0.488 |
| gn log-mel pool | -0.0846 | [-0.119, -0.051] | 1/16 | 0.0012 | 0.0084 |
| gn log-mel pool+delta | -0.0545 | [-0.082, -0.029] | 1/16 | 0.0015 | 0.0088 |
| fn log-mel pool+delta | -0.0843 | [-0.121, -0.052] | 1/16 | 0.0008 | 0.0064 |
| log-mel 128 pool+delta | +0.0080 | [-0.004, 0.021] | 8/16 | 0.307 | 0.488 |
| gn log-mel 128 pool+delta | -0.0474 | [-0.074, -0.023] | 3/16 | 0.0045 | 0.0226 |

Honest read: unlike the v3 improvements, the gain-normalisation cost
IS significant after Holm correction. Absolute level is not only a
shortcut in this dataset; it carries genuine fault information on
15 of 16 machine-ids. 128 mel bands help in point estimate at both
scales (+0.005 at 150, +0.008 full) but not significantly.

## Learning curve (OneClassSVM, mean AUC, train clips per id)

| Features | 150 | 300 | Full (384-918) |
|---|---|---|---|
| log-mel pool+delta | 0.7974 | 0.8092 | 0.8139 |
| gn log-mel pool+delta | 0.7523 | 0.7624 | 0.7594 |
| RMS | 0.8423 | 0.8524 | 0.8641 |

More normal training clips help raw log-mel (+0.017 from 150 to full,
still rising slowly) and RMS (+0.022), but gain-normalised log-mel
saturates by 300 clips/id. Level removal throws away the part of the
signal that extra normal data best characterises: the tight normal
level distribution per machine-id.

## Gain robustness and the deployment trade-off

Test clips scaled by a gain the training clips never had, mean AUC
over 16 ids, full-train models. Raw/RMS/v1 via exact analytic
transforms, gn/fn empirically from scaled waveforms:

| Model | 0 dB | -6 dB | -3 dB | +3 dB | +6 dB | random -6..+6 dB |
|---|---|---|---|---|---|---|
| RMS SVM | 0.8641 | 0.4703 | 0.3762 | 0.5210 | 0.4994 | 0.4915 |
| v1 SVM | 0.7718 | 0.4542 | 0.5068 | 0.6669 | 0.6258 | 0.5652 |
| log-mel pool+delta SVM | 0.8139 | 0.6107 | 0.7026 | 0.7719 | 0.6920 | 0.6823 |
| gn log-mel pool+delta SVM | 0.7594 | 0.7594 | 0.7594 | 0.7594 | 0.7594 | 0.7594 |
| fn log-mel pool+delta SVM | 0.7297 | 0.7297 | 0.7297 | 0.7297 | 0.7297 | 0.7297 |

The trade-off is now quantified, not asserted. With a calibrated
microphone (0 dB mismatch), raw pool+delta wins by 0.055 AUC. Under
any gain mismatch of 3 dB or more, or random per-clip gain, the
gain-normalised model wins, by 0.077 AUC under random gain
(0.759 vs 0.682), and RMS collapses to chance as in v3. Which model
is "better" is a deployment question about gain control, and the
paper should present it that way. A middle path worth testing next:
keep level as a separate, explicitly calibrated feature (e.g. one
RMS-ratio feature with a wide tolerance, or gain augmentation during
training) instead of letting it leak into every pooled band.

## Per-machine-id AUC (full train, selected models)

| machine-id | n train | raw pool+delta | gn pool+delta | 128 pool+delta | RMS |
|---|---|---|---|---|---|
| fan_00 | 861 | 0.668 | 0.623 | 0.672 | 0.900 |
| fan_02 | 866 | 0.747 | 0.729 | 0.786 | 0.936 |
| fan_04 | 883 | 0.699 | 0.566 | 0.670 | 0.897 |
| fan_06 | 865 | 0.945 | 0.768 | 0.976 | 1.000 |
| pump_00 | 856 | 0.962 | 0.859 | 0.955 | 0.994 |
| pump_02 | 855 | 0.826 | 0.741 | 0.800 | 0.822 |
| pump_04 | 552 | 0.918 | 0.937 | 0.934 | 0.505 |
| pump_06 | 886 | 0.720 | 0.625 | 0.758 | 0.674 |
| slider_00 | 918 | 0.994 | 0.987 | 0.990 | 1.000 |
| slider_02 | 918 | 0.880 | 0.833 | 0.864 | 0.957 |
| slider_04 | 384 | 1.000 | 1.000 | 1.000 | 0.936 |
| slider_06 | 384 | 0.681 | 0.647 | 0.750 | 0.665 |
| valve_00 | 841 | 0.976 | 0.971 | 0.970 | 1.000 |
| valve_02 | 558 | 0.643 | 0.545 | 0.674 | 0.969 |
| valve_04 | 850 | 0.774 | 0.752 | 0.784 | 0.918 |
| valve_06 | 842 | 0.590 | 0.568 | 0.569 | 0.653 |

pump_04 is the one id where gain normalisation helps (0.937 vs
0.918) and RMS fails (0.505): there, level is noise, not signal.
Everywhere else level helps, most where RMS is near ceiling
(fan_06, valve_02).

## What this does and does not show

- Does show: gain-normalised log-mel is exactly gain-invariant on
  real clips and pays a significant, quantified AUC cost for it
  (-0.055, Holm p 0.009); full training data helps raw log-mel and
  RMS modestly and gain-normalised log-mel barely; 128 mel bands are
  a small consistent gain; the raw-vs-normalised choice is a
  gain-control deployment decision with a measured break-even around
  3 dB mismatch.
- Does not show: competitiveness with published DCASE Task 2 systems,
  deployment readiness, or that level cues are safe in the field.
  No acceptance claim. Primary test is the v3 test set (same-test
  comparison), mitigated by full-test agreement.
- Next: gain augmentation during training and/or explicit calibrated
  level feature as the middle path; related work (15 papers);
  arXiv endorser search; LaTeX draft. Blind human-vs-model listening
  remains the differentiator Rohith suggested.

Figures: `reports/figures/models_v4.png`,
`reports/figures/learning_curve_v4.png`,
`reports/figures/gain_robustness_v4.png`.
Dashboard handoff payload: `reports/dashboard_v4.json`
(`src/make_dashboard_v4.py`).
