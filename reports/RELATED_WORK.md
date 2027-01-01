# Related work: 15 papers (started 1 Jan 2027)

Purpose: the citation backbone for the AI Mechanic paper draft
(synthetic-to-real collapse, level shortcut, gain robustness).
Each entry: full citation, what it establishes, and how this
project uses or differs from it. Citations were checked against
publisher/arXiv/DCASE records on 1 Jan 2027; page numbers are
given where verified. This is a reading list with relevance
notes, not a claim that every paper has been read in full yet:
entries marked [read-abstract] still need a full read before the
draft cites their details.

## Datasets and task definition

1. H. Purohit, R. Tanabe, K. Ichige, T. Endo, Y. Nikaido,
   K. Suefusa, and Y. Kawaguchi, "MIMII Dataset: Sound Dataset
   for Malfunctioning Industrial Machine Investigation and
   Inspection," Proc. DCASE Workshop, 2019, pp. 209-213.
   doi:10.33682/m76f-d618; arXiv:1909.09347.
   The real-machine dataset this project evaluates on (fan, pump,
   valve, slide rail; normal-only training, real faults, factory
   background noise mixed in). Cite for data provenance and for
   the autoencoder baseline numbers that set the honest scale:
   published systems are far above our pooled-embedding SVM, which
   is why the paper angle is failure analysis, not SOTA.

2. Y. Koizumi, S. Saito, H. Uematsu, N. Harada, and K. Imoto,
   "ToyADMOS: A Dataset of Miniature-Machine Operating Sounds for
   Anomalous Sound Detection," Proc. IEEE WASPAA, 2019,
   pp. 308-312.
   The toy-machine half of DCASE 2020 Task 2. We use only the
   MIMII half; cite to explain what the full task contains and
   why our numbers are not directly comparable to challenge
   leaderboards (different machine mix, dev split only).

3. Y. Koizumi, Y. Kawaguchi, K. Imoto, T. Nakamura, Y. Nikaido,
   R. Tanabe, H. Purohit, K. Suefusa, T. Endo, M. Yasuda, and
   N. Harada, "Description and Discussion on DCASE2020 Challenge
   Task2: Unsupervised Anomalous Sound Detection for Machine
   Condition Monitoring," Proc. DCASE Workshop, 2020, pp. 81-85.
   arXiv:2006.05822.
   Task definition, baseline (log-mel frame autoencoder, 128 mel,
   5-frame context: the geometry our logmel.py follows at 64/128
   mel), and the two winning ideas (outlier exposure, machine-id
   classification features). Cite for protocol and to position
   our per-machine-id one-class setup against the field.

4. R. Tanabe, H. Purohit, K. Dohi, T. Endo, Y. Nikaido,
   T. Nakamura, and Y. Kawaguchi, "MIMII DUE: Sound Dataset for
   Malfunctioning Industrial Machine Investigation and Inspection
   with Domain Shifts due to Changes in Operational and
   Environmental Conditions," arXiv:2105.02702, 2021.
   Domain-shifted successor to MIMII (operational and
   environmental condition changes). Directly relevant framing:
   the field already knows deployment conditions shift; our gain
   probe is one controlled, exactly-transformable instance of
   environmental shift. Candidate dataset for a v7 external check.

5. N. Harada, D. Niizumi, D. Takeuchi, Y. Ohishi, M. Yasuda, and
   S. Saito, "ToyADMOS2: Another Dataset of Miniature-Machine
   Operating Sounds for Anomalous Sound Detection under Domain
   Shift Conditions," Proc. DCASE Workshop, 2021, pp. 1-5.
   arXiv:2106.02369.
   Domain-shift evaluation design on toy machines (microphone
   position, operating conditions). Cite alongside MIMII DUE for
   how shift robustness is normally benchmarked with recorded
   shifts, versus our analytic gain transforms.

6. K. Dohi, T. Nishida, H. Purohit, R. Tanabe, T. Endo,
   M. Yamamoto, Y. Nikaido, and Y. Kawaguchi, "MIMII DG: Sound
   Dataset for Malfunctioning Industrial Machine Investigation
   and Inspection for Domain Generalization Task," Proc. DCASE
   Workshop, 2022; arXiv:2205.13879.
   Domain-generalisation benchmark: multiple values of the
   shift-causing parameter, hard-to-detect shifts. Closest
   dataset-level relative of our question (perform regardless of
   domain vs adapt). Cite for the generalisation-vs-adaptation
   distinction our gn/augmentation/level-weight choices map onto.

## Anomalous sound detection methods

7. Y. Koizumi, S. Saito, H. Uematsu, Y. Kawachi, and N. Harada,
   "Unsupervised Detection of Anomalous Sound Based on Deep
   Learning and the Neyman-Pearson Lemma," IEEE/ACM Trans. Audio,
   Speech, Lang. Process., vol. 27, no. 1, pp. 212-224, 2019.
   doi:10.1109/TASLP.2018.2877258.
   Foundational objective-function paper: maximise TPR at low
   FPR, simulate anomalies by rejection sampling. Supports our
   reporting false-alarm rate under shift alongside AUC (v5/v6):
   threshold behaviour at a fixed operating point is a first-class
   metric in this literature, not an afterthought.

8. E. Marchi, F. Vesperini, F. Eyben, S. Squartini, and
   B. Schuller, "A Novel Approach for Automatic Acoustic Novelty
   Detection Using a Denoising Autoencoder with Bidirectional
   LSTM Neural Networks," Proc. IEEE ICASSP, 2015. [read-abstract]
   Pre-MIMII acoustic novelty detection with denoising
   autoencoders on auditory spectral features. Cite for lineage:
   reconstruction-error scoring predates the DCASE task; our
   frame autoencoder (v3, 0.6840) sits in this family and its
   weakness at CPU scale is part of the failure story.

9. K. Suefusa, T. Nishida, H. Purohit, R. Tanabe, T. Endo, and
   Y. Kawaguchi, "Anomalous Sound Detection Based on
   Interpolation Deep Neural Network," Proc. IEEE ICASSP, 2020,
   pp. 271-275. arXiv:2005.09234.
   Predict a removed centre spectrogram frame from context;
   reported 27% AUC improvement, especially on non-stationary
   machines. Contrast with our pooled summary: temporal structure
   is exactly what mean/std/p95/delta pooling discards, which
   bounds what our detector can ever hear.

10. H. Purohit, R. Tanabe, T. Endo, K. Suefusa, Y. Nikaido, and
    Y. Kawaguchi, "Deep Autoencoding GMM-Based Unsupervised
    Anomaly Detection in Acoustic Signals and Its Hyper-Parameter
    Optimization," Proc. DCASE Workshop, 2020, pp. 175-179.
    Autoencoder embeddings plus GMM density, with hyperparameter
    search. Nearest published relative of our embedding-plus-
    one-class-model design; cite when arguing the detector head
    is standard and the contribution is the level/gain analysis,
    not the architecture.

11. K. Wilkinghoff, "Using Look, Listen, and Learn Embeddings for
    Detecting Anomalous Sounds in Machine Condition Monitoring,"
    Proc. DCASE Workshop, 2020.
    Pre-trained L3 embeddings plus open-set backend significantly
    beat the DCASE 2020 baseline. Cite for the pre-trained-
    embedding route we deliberately did not take (lightweight,
    from-scratch constraint), and as evidence representation
    quality, not the one-class head, drives leaderboard gaps.

12. K. Dohi, T. Endo, and Y. Kawaguchi, "Disentangling Physical
    Parameters for Anomalous Sound Detection under Domain
    Shifts," Proc. EUSIPCO, 2022, pp. 279-283.
    arXiv:2111.06539.
    Constrain normalising-flow latents to represent the physical
    shift parameter (slide-rail velocity), score in the invariant
    subspace. Conceptually the learned version of our v6 design:
    isolate the shift factor (there velocity, here level) instead
    of letting it contaminate every dimension. Key citation for
    the explicit-scalar motivation.

## One-class methods and shortcut framing

13. B. Scholkopf, J. C. Platt, J. Shawe-Taylor, A. J. Smola, and
    R. C. Williamson, "Estimating the Support of a
    High-Dimensional Distribution," Neural Computation, vol. 13,
    no. 7, pp. 1443-1471, 2001.
    The one-class SVM used throughout v2-v6. Cite for the
    detector and for nu as an upper bound on the training
    outlier fraction (nu=0.05 in our protocol).

14. F. T. Liu, K. M. Ting, and Z.-H. Zhou, "Isolation Forest,"
    Proc. IEEE ICDM, 2008, pp. 413-422.
    doi:10.1109/ICDM.2008.17.
    The v1 synthetic detector (AUC 0.946 synthetic, 0.689 real).
    Cite in the synthetic-to-real collapse section; the detector
    did not change between synthetic and real, the data did.

15. R. Geirhos, J.-H. Jacobsen, C. Michaelis, R. Zemel,
    W. Brendel, M. Bethge, and F. A. Wichmann, "Shortcut Learning
    in Deep Neural Networks," Nature Machine Intelligence,
    vol. 2, pp. 665-673, 2020. doi:10.1038/s42256-020-00257-z.
    Framing citation for the level shortcut: a decision rule
    (absolute loudness, RMS AUC 0.8641) that performs well on the
    benchmark and fails under a deployment-realistic shift
    (gain change), invisible in our RMS-normalised synthetic
    benchmark by construction. Also supports stress-test
    methodology: report the shift probe, not only the headline.

## Gaps to fill before draft

- A gain/volume robustness reference specific to audio ASD, if
  one exists; none found in this pass, which may itself be part
  of the contribution claim, stated carefully as "we found no
  prior gain-shift probe on MIMII" only after a fuller search.
- DCASE 2021/2022 Task 2 description papers (domain shift and
  domain generalisation editions) for the task-evolution arc.
- Partial AUC / low-FPR evaluation reference for the threshold
  metrics section (Koizumi 2019 covers part of this).
