"""Paper v6: explicit calibrated level feature (gn + one scalar).

V4: raw log-mel pool+delta 0.8139 calibrated, gn (level deleted)
0.7594 everywhere. V5: gain augmentation interpolates, aug3
0.7743/0.7362 calibrated/random, beats neither end. V6 tests the
remaining middle path named in V5_NOTES: keep the gain-normalised
embedding and append absolute level as ONE explicit scalar (the
log-mel grand mean removed by gn), with a controlled weight.

Why this might differ from raw/aug: in raw, level enters through
all 2*n_mel mean/p95 dimensions, so a gain shift moves the point
along a long diagonal in feature space and the RBF kernel sees a
large distance. Here level is one dimension whose influence is set
by a single weight w, applied AFTER standardisation (applying it
before StandardScaler would be erased by the scaler). w=0 is gn,
w=1 gives level the weight of one gn dimension out of 257,
w>>1 approaches a level-only detector. The sweep therefore traces
the same raw<->gn trade-off as v5's tolerance width, but with the
level trust made explicit and tunable per deployment belief.

Variants (full train, same validation/primary test clips as
v3/v4/v5, OneClassSVM per machine-id, threshold = 95th percentile
of unaugmented validation-normal scores):
  raw64 / gn64 / aug3_64 / raw128 / gn128   paired baselines
  gn64_level_w{0.5,1,2,4,8,16}   weight sweep at 64 mel
  gn128_level_w{1,4,8}           weight sweep at 128 mel
  level_only                     the scalar alone (cf. RMS, v3/v4)
  gn64_level_w{2,4,8}_aug3       level scalar gain-augmented
                                 -3,0,+3 dB in training (replicating
                                 rows, shifting only the scalar);
                                 scaler fit on augmented train, as v5
  gn64_level_w4_aug6             same at -6,-3,0,+3,+6 dB

Gain robustness is exact: a test gain shifts only the level scalar
(src/logmel.py: shift_level_gain, unit-tested against scaled
waveforms); gn columns are invariant. Random-gain draws per
machine-id use seed 42 exactly as v5, so random-gain numbers are
paired with v5's. Significance: paired per machine-id vs gn64,
raw64 and aug3_64 at 0 dB and under random gain, Holm within each
family (family = all other models, so correction is conservative).

Outputs: reports/metrics_v6.json, reports/scores_v6.npz
(gitignored), reports/figures/*_v6.png. Feature cache reused from
v4 (reports/features_v4.npz via train_v4.get_data).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

sys.path.insert(0, str(Path(__file__).parent))
from logmel import (gain_augment_pooled, gn_plus_level,  # noqa: E402
                    level_scalar_from_pooled, shift_level_gain,
                    shift_pooled_gain)
from stats import (auc_bootstrap_ci, bootstrap_mean_ci,  # noqa: E402
                   holm_correction, paired_comparison)
from train_v3 import evaluate  # noqa: E402
from train_v4 import IDS, MACHINES, block_matrix, get_data, splits  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "reports" / "figures"

# name -> (kind, n_mel, level weight or None, train gains dB or None)
# kind: raw/gn pooled, aug pooled, gn+level, level-only.
MODELS = {
    "raw64": ("raw", 64, None, None),
    "gn64": ("gn", 64, None, None),
    "aug3_64": ("aug", 64, None, [-3, 0, 3]),
    "raw128": ("raw", 128, None, None),
    "gn128": ("gn", 128, None, None),
    "gn64_level_w0.5": ("gn_level", 64, 0.5, None),
    "gn64_level_w1": ("gn_level", 64, 1.0, None),
    "gn64_level_w2": ("gn_level", 64, 2.0, None),
    "gn64_level_w4": ("gn_level", 64, 4.0, None),
    "gn64_level_w8": ("gn_level", 64, 8.0, None),
    "gn64_level_w16": ("gn_level", 64, 16.0, None),
    "gn128_level_w1": ("gn_level", 128, 1.0, None),
    "gn128_level_w4": ("gn_level", 128, 4.0, None),
    "gn128_level_w8": ("gn_level", 128, 8.0, None),
    "level_only": ("level", 64, 1.0, None),
    "gn64_level_w2_aug3": ("gn_level", 64, 2.0, [-3, 0, 3]),
    "gn64_level_w4_aug3": ("gn_level", 64, 4.0, [-3, 0, 3]),
    "gn64_level_w8_aug3": ("gn_level", 64, 8.0, [-3, 0, 3]),
    "gn64_level_w4_aug6": ("gn_level", 64, 4.0, [-6, -3, 0, 3, 6]),
}
SCENARIOS = ["-12dB", "-6dB", "-3dB", "+3dB", "+6dB", "+12dB",
             "random_uniform_-6_to_+6dB"]


def feature_matrix(d: dict, kind: str, n_mel: int) -> np.ndarray:
    raw = block_matrix(d, "logmel_pool_delta" if n_mel == 64
                       else "logmel128_pool_delta")
    if kind in ("raw", "aug"):
        return raw
    gn = block_matrix(d, "gn_logmel_pool_delta" if n_mel == 64
                      else "gn_logmel128_pool_delta")
    if kind == "gn":
        return gn
    if kind == "gn_level":
        return gn_plus_level(gn, raw, n_mel)
    if kind == "level":
        return level_scalar_from_pooled(raw, n_mel)
    raise ValueError(kind)


def shift_matrix(X, kind, n_mel, gains_db):
    if kind == "gn":
        return X  # invariant by construction, verified in v4
    if kind in ("raw", "aug"):
        return shift_pooled_gain(X, gains_db, n_mel)
    return shift_level_gain(X, gains_db)  # gn_level / level


class LevelDetector:
    """OneClassSVM; level weight applied after standardisation."""

    def __init__(self, kind, n_mel, weight, gains):
        self.kind, self.n_mel = kind, n_mel
        self.weight, self.gains = weight, gains
        self.scaler = StandardScaler()

    def _augment(self, X):
        if self.gains is None:
            return X
        if self.kind == "aug":
            return gain_augment_pooled(X, self.gains, self.n_mel)
        return np.vstack([shift_level_gain(X, g) for g in self.gains])

    def _transform(self, X):
        Z = self.scaler.transform(np.asarray(X, dtype=np.float64))
        if self.kind == "gn_level":
            Z = Z.copy()
            Z[:, -1] *= self.weight
        return Z

    def fit(self, Xtr, Xval):
        X_aug = self._augment(np.asarray(Xtr, dtype=np.float64))
        self.scaler.fit(X_aug)
        self.model = OneClassSVM(kernel="rbf", gamma="scale",
                                 nu=0.05).fit(self._transform(X_aug))
        self.threshold = float(np.percentile(self.scores(Xval), 95))
        self.n_train_augmented = int(len(X_aug))
        return self

    def scores(self, X):
        return -self.model.score_samples(self._transform(X))


def run_models(d: dict):
    y_all = d["label"].astype(int)
    # Same fixed random-gain draws as v5 (seed 42, per machine-id,
    # drawn before any model is fit) so random-gain AUCs pair with v5.
    rng_fixed = np.random.default_rng(42)
    random_gains = {}
    for machine in MACHINES:
        for mid in IDS:
            _, _, te, _ = splits(d, machine, mid)
            random_gains[f"{machine}_{mid}"] = rng_fixed.uniform(
                -6, 6, len(te))
    results, test_scores = {}, {}
    for name, (kind, n_mel, weight, gains) in MODELS.items():
        X = feature_matrix(d, kind, n_mel)
        per_id, ys, preds, full_aucs = {}, [], [], []
        scen_aucs = {s: [] for s in SCENARIOS}
        scen_far = {s: [] for s in SCENARIOS}
        test_scores[name] = {}
        for machine in MACHINES:
            for mid in IDS:
                key = f"{machine}_{mid}"
                tr, va, te, te_full = splits(d, machine, mid)
                det = LevelDetector(kind, n_mel, weight,
                                    gains).fit(X[tr], X[va])
                s = det.scores(X[te])
                per_id[key] = evaluate(y_all[te], s, det.threshold)
                per_id[key]["auc_ci95"] = auc_bootstrap_ci(
                    y_all[te], s)["ci95"]
                per_id[key]["n_train"] = int(len(tr))
                per_id[key]["n_train_augmented"] = (
                    det.n_train_augmented)
                full_aucs.append(roc_auc_score(
                    y_all[te_full], det.scores(X[te_full])))
                per_id[key]["full_test_auc"] = float(full_aucs[-1])
                test_scores[name][key] = s
                ys.append(y_all[te])
                preds.append((s > det.threshold).astype(int))
                for scen in SCENARIOS:
                    g = (random_gains[key] if scen.startswith("random")
                         else float(scen.replace("dB", "")))
                    s_shift = det.scores(
                        shift_matrix(X[te], kind, n_mel, g))
                    scen_aucs[scen].append(
                        roc_auc_score(y_all[te], s_shift))
                    scen_far[scen].append(float(
                        (s_shift[y_all[te] == 0]
                         > det.threshold).mean()))
                per_id[key]["random_gain_auc"] = float(
                    scen_aucs["random_uniform_-6_to_+6dB"][-1])
        aucs = np.array([per_id[f"{m}_{i}"]["roc_auc"]
                         for m in MACHINES for i in IDS])
        y_cat, p_cat = np.concatenate(ys), np.concatenate(preds)
        results[name] = {
            "kind": kind, "n_mel": n_mel, "level_weight": weight,
            "train_gains_db": gains,
            "per_machine_id": per_id,
            "mean_auc": float(aucs.mean()),
            "mean_auc_ci95_over_machine_ids":
                bootstrap_mean_ci(aucs)["ci95"],
            "full_test_mean_auc": float(np.mean(full_aucs)),
            "per_machine_mean_auc": {
                m: float(np.mean([per_id[f"{m}_{i}"]["roc_auc"]
                                  for i in IDS])) for m in MACHINES},
            "gain_robustness_mean_auc": {
                s: float(np.mean(v)) for s, v in scen_aucs.items()},
            "gain_robustness_per_id_auc": {
                s: [float(x) for x in v]
                for s, v in scen_aucs.items()},
            "false_alarm_rate_primary_normals": {
                "0dB": float(p_cat[y_cat == 0].mean()),
                **{s: float(np.mean(v))
                   for s, v in scen_far.items()}},
            "pooled_threshold_metrics": {
                "accuracy": float(accuracy_score(y_cat, p_cat)),
                "precision": float(precision_score(y_cat, p_cat)),
                "recall": float(recall_score(y_cat, p_cat)),
                "f1": float(f1_score(y_cat, p_cat)),
                "false_alarm_rate": float(p_cat[y_cat == 0].mean()),
                "confusion_matrix":
                    confusion_matrix(y_cat, p_cat).tolist()}}
        print(name, "meanAUC", round(results[name]["mean_auc"], 4),
              "fullTest", round(results[name]["full_test_mean_auc"], 4),
              "randomGain",
              round(results[name]["gain_robustness_mean_auc"]
                    ["random_uniform_-6_to_+6dB"], 4),
              "-6dB", round(results[name]["gain_robustness_mean_auc"]
                            ["-6dB"], 4),
              "+6dB", round(results[name]["gain_robustness_mean_auc"]
                            ["+6dB"], 4), flush=True)
    return results, test_scores


def run_significance(results: dict) -> dict:
    def aucs(name, field):
        if field == "0dB":
            return np.array([results[name]["per_machine_id"]
                             [f"{m}_{i}"]["roc_auc"]
                             for m in MACHINES for i in IDS])
        return np.array(results[name]["gain_robustness_per_id_auc"]
                        [field])

    out = {}
    for field in ["0dB", "random_uniform_-6_to_+6dB"]:
        for baseline in ["gn64", "raw64", "aug3_64"]:
            comps, raw_p = {}, {}
            for name in results:
                if name == baseline:
                    continue
                comps[name] = paired_comparison(
                    aucs(name, field), aucs(baseline, field))
                raw_p[name] = comps[name]["wilcoxon_p"]
            for name, p_adj in holm_correction(raw_p).items():
                comps[name]["wilcoxon_p_holm"] = p_adj
            out[f"{field}_vs_{baseline}"] = comps
    return out


def figures(results: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)

    names = list(results)
    x = np.arange(len(names))
    plt.figure(figsize=(13, 4.5))
    plt.bar(x - 0.2, [results[n]["mean_auc"] for n in names], 0.4,
            label="0 dB (calibrated)")
    plt.bar(x + 0.2, [results[n]["gain_robustness_mean_auc"]
                      ["random_uniform_-6_to_+6dB"] for n in names],
            0.4, label="random -6..+6 dB test gain")
    plt.axhline(0.5, ls="--", color="grey")
    plt.ylabel("Mean AUC over 16 machine-ids")
    plt.ylim(0.3, 1.0)
    plt.title("Paper v6: gn + explicit level scalar, calibrated vs "
              "random gain")
    plt.xticks(x, names, rotation=30, ha="right", fontsize=8)
    plt.legend(); plt.tight_layout()
    plt.savefig(FIG / "models_v6.png", dpi=200); plt.close()

    plt.figure(figsize=(9, 4.5))
    for name in ["raw64", "aug3_64", "gn64", "gn64_level_w2",
                 "gn64_level_w4", "gn64_level_w8",
                 "gn64_level_w4_aug3", "level_only"]:
        pts = results[name]["gain_robustness_mean_auc"]
        xs = ["-12", "-6", "-3", "0", "+3", "+6", "+12"]
        ys = [pts["-12dB"], pts["-6dB"], pts["-3dB"],
              results[name]["mean_auc"], pts["+3dB"], pts["+6dB"],
              pts["+12dB"]]
        plt.plot(xs, ys, "o-", label=name)
    plt.axhline(0.5, ls="--", color="grey")
    plt.xlabel("Test-only gain shift (dB), training unchanged")
    plt.ylabel("Mean AUC over 16 machine-ids")
    plt.title("Gain robustness v6: explicit level weight vs shift")
    plt.legend(fontsize=8); plt.tight_layout()
    plt.savefig(FIG / "gain_robustness_v6.png", dpi=200); plt.close()

    sweep = [(0.0, "gn64"), (0.5, "gn64_level_w0.5"),
             (1.0, "gn64_level_w1"), (2.0, "gn64_level_w2"),
             (4.0, "gn64_level_w4"), (8.0, "gn64_level_w8"),
             (16.0, "gn64_level_w16")]
    plt.figure(figsize=(7, 4.5))
    plt.plot([w for w, _ in sweep],
             [results[n]["mean_auc"] for _, n in sweep],
             "o-", label="0 dB")
    plt.plot([w for w, _ in sweep],
             [results[n]["gain_robustness_mean_auc"]
              ["random_uniform_-6_to_+6dB"] for _, n in sweep],
             "o-", label="random -6..+6 dB")
    plt.axhline(results["raw64"]["mean_auc"], ls="--", color="grey",
                label="raw64 calibrated")
    plt.axhline(results["aug3_64"]["mean_auc"], ls=":", color="grey",
                label="aug3_64 calibrated")
    plt.xscale("symlog", linthresh=0.5)
    plt.xticks([w for w, _ in sweep], [str(w) for w, _ in sweep])
    plt.xlabel("Level weight w (post-standardisation, 0 = gn)")
    plt.ylabel("Mean AUC over 16 machine-ids")
    plt.title("Level-weight trade-off v6 (64 mel)")
    plt.legend(fontsize=8); plt.tight_layout()
    plt.savefig(FIG / "level_weight_v6.png", dpi=200); plt.close()


if __name__ == "__main__":
    d = get_data()
    print("data", {k: v.shape for k, v in d.items()
                   if k.startswith("X_")}, flush=True)
    results, test_scores = run_models(d)
    sig = run_significance(results)
    figures(results)
    np.savez_compressed(
        ROOT / "reports" / "scores_v6.npz",
        **{f"{name}|{key}": s for name, per in test_scores.items()
           for key, s in per.items()})
    report = {
        "dataset": ("DCASE 2020 Task2 dev derived from MIMII "
                    "(Zenodo 3678171 / 3384388, CC BY-SA 4.0); "
                    "fan+pump+slider+valve, ids 00/02/04/06, ALL "
                    f"train/test clips, {int(len(d['label']))} clips "
                    "(same feature cache as v4/v5)"),
        "protocol": ("per machine-id OneClassSVM, normal-only, full "
                     "train (384-918/id before augmentation); "
                     "validation = train-pool[150:200] unaugmented, "
                     "threshold 95th pct validation-normal; primary "
                     "test = first 50 normal + 50 anomaly per id, "
                     "identical clips to v3/v4/v5; full-test mean "
                     "AUC secondary; level scalar = log-mel grand "
                     "mean (mean of raw pooled mean-block) appended "
                     "to gn embedding, weight applied AFTER "
                     "StandardScaler; level-augmented variants "
                     "replicate train rows shifting only the scalar, "
                     "scaler fit on augmented train; robustness "
                     "analytic transforms (only scalar shifts), gn "
                     "invariant by construction; random-gain draws "
                     "per machine-id seed 42, identical to v5"),
        "models": results,
        "significance": sig,
        "notes": ("Explicit level feature was named as the next "
                  "experiment in v5 before v6 was run; weight grid "
                  "and level-augmentation variants were fixed in "
                  "src/train_v6.py before running. Primary test "
                  "clips are the v3/v4/v5 test clips, so v6 is a "
                  "same-test comparison, not a fresh held-out "
                  "confirmation. Full-test AUC uses clips beyond "
                  "the first 50/50. No acceptance or SOTA claim.")}
    (ROOT / "reports" / "metrics_v6.json").write_text(
        json.dumps(report, indent=2))
    print("wrote reports/metrics_v6.json, scores_v6.npz, figures")
