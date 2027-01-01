# AI Mechanic Paper Tracker

Started 29 Dec 2026. Honest verdict: publishable as arXiv preprint and workshop paper after real data work. Not top conference ready yet, synthetic only AUC 0.946.

## Routes checked
- [x] MIMII official: valves pumps fans slide rails, normal only training, Zenodo download, cite Purohit et al DCASE 2019
- [x] DCASE 2026 Task2 closed 15 Jun 2026, workshop papers closed 12 Jul 2026, next cycle 2027 expected Apr to Jul
- [x] ICASSP 2027 closed 23 Sep 2026, next 2028
- [x] arXiv: endorsement needed first paper, since 21 Jan 2026 institutional email alone not enough, need personal endorsement or prior paper plus institutional email
- [x] LinkedIn DCASE community confirms deadlines above
- [x] Reddit search no useful direct result, community advice: blog, feedback, preprint, workshop

## Tasks
- [x] Synthetic v1, IsolationForest, AUC 0.946, 29 Dec 2026
- [x] Download MIMII subset fan pump, done 29 Dec 2026: DCASE2020 dev (MIMII derived) fan+pump ids 00/02, 1200 clips, src/download_mimii.py
- [x] Train same features on MIMII, done 29 Dec 2026: IF mean AUC 0.689 v1, 0.692 v1+periodicity, per id in reports/metrics_v2.json
- [x] Baselines autoencoder, OneClassSVM, done 29 Dec 2026: SVM v1 mean AUC 0.795 best, autoencoder v1 0.769
- [x] Periodicity features, ablation, done 29 Dec 2026: synthetic imbalance recall 0.353 to 0.647 with periodicity, AUC 0.948 to 0.951; on MIMII periodicity did not help SVM/AE, IF +0.003 only. Ablation: time features alone 0.769 beat MFCC 0.661
- [x] Figures spectrogram ROC confusion ablation, done 29 Dec 2026 in reports/figures. Stats significance still pending
- [ ] Related work 15 papers, by 9 Feb 2027
- [ ] Draft 4 to 6 pages LaTeX, by 16 Feb 2027
- [ ] Find arXiv endorser IIIT faculty or cited author, by 16 Feb 2027
- [ ] GitHub public reproducible, by 23 Feb 2027
- [ ] Submit arXiv cs.SD or eess.AS, by 2 Mar 2027
- [ ] Submit DCASE 2027 workshop when call opens, expected Jul 2027

## Risks
Novelty low if only IsolationForest on MIMII. Angle: lightweight CPU, periodicity features, blind human vs model, failure analysis. That is workshop story.

## V2 honest findings 29 Dec 2026
Real data is much harder: synthetic AUC 0.95 drops to 0.69 IsolationForest, 0.80 OneClassSVM on MIMII fan/pump subset. Periodicity fixes synthetic imbalance partly, does not generalise to MIMII yet. Next: log mel spectrogram embeddings or DCASE baseline autoencoder on frames, more train clips per id (100 used of ~1000 available), all machine types and ids, stats.

Git rule 29 Dec 2026: commit and push new AI Mechanic changes to GitHub every time.

Rohith review 29 Dec 2026: DCASE Task2 established, idea not novel, published AUC fan 0.888 pump 0.941 vs ours 0.795. Angle failure story synthetic collapse, blind listening vs model, arXiv workshop.

## V3 batch done 30 Dec 2026
- [x] Frame-level log-mel embeddings vs current features: pooled log-mel SVM 0.7884, pool+delta 0.7974, frame AE (64 mel, 5-frame context, MLP 128-32-128) 0.6840, vs v1 SVM 0.7671 / IF 0.6539 mean AUC over 16 ids. Frame AE at CPU scale is weak; pooled embeddings win in point estimate.
- [x] More clips and all machine types/ids: fan+pump+slider+valve x 00/02/04/06, 4800 clips, 150 train/id (v2: 100, 4 ids). Learning curve 50/100/150: log-mel 0.7468/0.7781/0.7884 still improving, RMS saturates.
- [x] Significance stats: bootstrap CIs over machine-ids, paired Wilcoxon/sign vs v1 SVM, Holm correction. Only IF deficit significant after correction; log-mel +0.030, RMS +0.075 not significant at n=16.
- [x] Level-shortcut finding: 3 RMS features SVM 0.8423 best overall, but gain probe -6..+6 dB test-only collapses RMS/time to chance 0.34-0.55; log-mel pool degrades least. Second synthetic-to-real failure mode: synthetic was RMS-normalised so shortcut was invisible.
- [x] Figures models/learning-curve/gain-robustness v3, reports/V3_NOTES.md, reports/dashboard_v3.json for dashboard sync.
- Next: gain-normalised log-mel pooling, full ~900-1000 train clips/id, 128 mel, related work 15 papers by 9 Feb 2027, endorser by 16 Feb, LaTeX draft by 16 Feb. Angle strengthened: synthetic collapse + level shortcut + gain brittleness + blind human vs model. Still no acceptance/SOTA claim.

## V4 batch done 31 Dec 2026
- [x] Gain-normalised log-mel pooling: per-clip level removal (gn) pool+delta 0.7594 full train vs raw 0.8139, cost -0.0545 significant after Holm (p 0.0088, worse 15/16 ids). Per-frame shape-only (fn) 0.7297. Exactly gain-invariant empirically from scaled waveforms (-6/+6/random dB AUC unchanged). Trade-off quantified: raw wins calibrated, gn wins at >=3 dB mismatch (random gain 0.759 vs 0.682), RMS 0.8641 collapses to chance under gain change.
- [x] Full training set: all 18,019 clips, 434-968 train/id (384-918 after validation segment), same val/primary test as v3, full-test secondary agrees within 0.005. Learning curve 150/300/full: raw pool+delta 0.7974/0.8092/0.8139, gn 0.7523/0.7624/0.7594 (saturates), RMS 0.8423/0.8524/0.8641. 128 mel raw 0.8219 (+0.008, not significant), gn128 0.7666.
- [x] Figures models/learning-curve/gain-robustness v4, reports/V4_NOTES.md, reports/dashboard_v4.json for dashboard sync. Tests 20 passed incl. gain-invariance unit tests.
- Next: gain augmentation during training and/or explicit calibrated level feature (middle path), related work 15 papers by 9 Feb 2027, endorser by 16 Feb, LaTeX draft by 16 Feb. Angle: synthetic collapse + level shortcut + quantified gain trade-off + blind human vs model. Still no acceptance/SOTA claim.

## V5 batch done 31 Dec 2026
- [x] Gain augmentation during training (exact on pooled embeddings, widths +/-3/+/-6/+/-12 dB, random U(-6,+6), 64/128 mel, scaler ablation): interpolates raw<->gn, beats neither end. aug3 0.7743 calibrated / 0.7362 random gain vs raw64 0.8139/0.6724, gn64 0.7594/0.7594; aug6 0.7525/0.7527 ~ gn within noise; gn128 0.7666 still best uncontrolled, raw128 0.8219 best calibrated. Calibrated cost of every aug variant significant vs raw (Holm); random-gain gain vs raw significant for all. FAR under +6 dB: raw 0.998, aug6 0.148, gn 0.091.
- [x] Figures models/gain-robustness/tolerance-width v5, reports/V5_NOTES.md, reports/dashboard_v5.json for dashboard sync. Tests 23 passed incl. augmentation-vs-waveform unit tests.
- Next: explicit calibrated level feature (gn + one level scalar, wide tolerance), related work 15 papers by 9 Feb 2027, endorser by 16 Feb, LaTeX draft by 16 Feb. Still no acceptance/SOTA claim.

## V6 batch done 1 Jan 2027
- [x] Explicit calibrated level feature: gn embedding + log-mel grand-mean scalar, weight after standardisation swept 0.5-16 (64 mel) and 1-8 (128 mel), level-only, level-scalar gain augmentation. Small weights dominate gn in point estimate at both ends (gn128_level_w1 0.7678/0.7678 vs gn128 0.7666; gn64_level_w2 0.7653/0.7568 vs aug3 0.7743/0.7362), FAR near nominal at +/-6 dB vs aug3 0.576/0.870. Nothing significant after Holm at n=16; raw still best calibrated. Level scalar alone 0.4610, worse than chance, vs RMS 0.8641: grand-mean log level is not loudness.
- [x] Figures models/gain-robustness/level-weight v6, reports/V6_NOTES.md, reports/dashboard_v6.json for dashboard sync. Tests 26 passed incl. level-feature unit tests.
- [x] Related work list started: reports/RELATED_WORK.md, 15 papers with citations and relevance notes (full reads still pending for some).
- Next: RMS-like level scalar (log mean energy) + gn weight sweep, related-work full reads, endorser by 16 Feb, LaTeX draft by 16 Feb. v5/v6 kept private from Rohith for now per Siddharth 1 Jan 2027. Still no acceptance/SOTA claim.
