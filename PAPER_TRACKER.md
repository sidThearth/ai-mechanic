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
