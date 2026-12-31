"""Paper v5: gain augmentation during training (the middle path).

V4 quantified the trade-off: raw log-mel pool+delta 0.8139 mean AUC
with a calibrated microphone but 0.6823 under random per-clip
-6..+6 dB test gain; gain-normalised (gn) 0.7594 everywhere. V5
tests the middle path named in V4_NOTES: keep level, but train with
gain augmentation so the detector learns a tolerance band around the
recorded level instead of trusting it exactly or deleting it.

Augmentation is exact on pooled embeddings (src/logmel.py:
gain_augment_pooled): a waveform gain adds a constant to the mean
and p95 blocks and leaves std/delta invariant, so each normal
training clip is replicated at a grid of gains with no waveform
work and no energy-floor approximation beyond v4's.

Models (full train, same validation/primary test clips as v3/v4,
OneClassSVM per machine-id, threshold = 95th percentile of
unaugmented validation-normal scores):
  raw64 / gn64 / raw128 / gn128   v4 baselines, recomputed paired
  aug3_64    gains -3,0,+3 dB (3x train)
  aug6_64    gains -6,-3,0,+3,+6 dB (5x)
  aug6dense_64  gains -6..+6 step 2 dB (7x)
  aug12_64   gains -12,-6,0,+6,+12 dB (5x, wider than test shift)
  augrand6_64   original + 4 random U(-6,+6) dB copies/clip, seed 42
  aug6_64_scalerorig  aug6 but StandardScaler fit on unaugmented
             train only, ablating how much of the effect is scaler
             variance inflation down-weighting level blocks
  aug6_128   aug6 at 128 mel bands

Scaler note: except the ablation, the scaler is fit on the
augmented training matrix, as a deployed pipeline would; that
inflates mean/p95 block variance and is part of the method.

Evaluation: primary test (first 50 normal + 50 anomaly/id) and
full-test AUC at 0 dB; gain robustness on primary test at
-12,-6,-3,+3,+6,+12 dB and random per-clip U(-6,+6) dB (seed 42,
same draws as v4), analytic transforms, gn invariant by
construction; false-alarm rate on primary test normals under each
shift at the unaugmented-validation threshold; paired significance
vs raw64 and vs gn64 at 0 dB and under random gain, Holm-corrected
within each family.

Outputs: reports/metrics_v5.json, reports/scores_v5.npz
(gitignored), reports/figures/*_v5.png. Feature cache reused from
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
from logmel import gain_augment_pooled, shift_pooled_gain  # noqa: E402
from stats import (auc_bootstrap_ci, bootstrap_mean_ci,  # noqa: E402
                   holm_correction, paired_comparison)
from train_v3 import evaluate  # noqa: E402
from train_v4 import IDS, MACHINES, block_matrix, get_data, splits  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "reports" / "figures"

# name -> (v4 block, n_mel, gains_db grid or "random6" or None,
#          scaler fit on augmented train?)
MODELS = {
    "raw64": ("logmel_pool_delta", 64, None, True),
    "gn64": ("gn_logmel_pool_delta", 64, None, True),
    "aug3_64": ("logmel_pool_delta", 64, [-3, 0, 3], True),
    "aug6_64": ("logmel_pool_delta", 64, [-6, -3, 0, 3, 6], True),
    "aug6dense_64": ("logmel_pool_delta", 64,
                      [-6, -4, -2, 0, 2, 4, 6], True),
    "aug12_64": ("logmel_pool_delta", 64, [-12, -6, 0, 6, 12], True),
    "augrand6_64": ("logmel_pool_delta", 64, "random6", True),
    "aug6_64_scalerorig": ("logmel_pool_delta", 64,
                           [-6, -3, 0, 3, 6], False),
    "raw128": ("logmel128_pool_delta", 128, None, True),
    "gn128": ("gn_logmel128_pool_delta", 128, None, True),
    "aug6_128": ("logmel128_pool_delta", 128, [-6, -3, 0, 3, 6], True),
}
SCENARIOS = ["-12dB", "-6dB", "-3dB", "+3dB", "+6dB", "+12dB",
             "random_uniform_-6_to_+6dB"]


def scenario_gains(scen: str, n: int, rng: np.random.Generator):
    if scen.startswith("random"):
        return rng.uniform(-6, 6, n)
    return np.full(n, float(scen.replace("dB", "")))


class AugDetector:
    """OneClassSVM with optional gain-augmented training matrix."""

    def __init__(self, gains, n_mel: int, scaler_on_augmented: bool,
                 rng: np.random.Generator):
        self.gains, self.n_mel = gains, n_mel
        self.scaler_on_augmented = scaler_on_augmented
        self.rng = rng
        self.scaler = StandardScaler()

    def _augment(self, X: np.ndarray) -> np.ndarray:
        if self.gains is None:
            return X
        if self.gains == "random6":
            copies = [X] + [shift_pooled_gain(
                X, self.rng.uniform(-6, 6, len(X)), self.n_mel)
                for _ in range(4)]
            return np.vstack(copies)
        return gain_augment_pooled(X, self.gains, self.n_mel)

    def fit(self, Xtr, Xval):
        X_aug = self._augment(np.asarray(Xtr, dtype=np.float64))
        self.scaler.fit(X_aug if self.scaler_on_augmented else Xtr)
        self.model = OneClassSVM(kernel="rbf", gamma="scale",
                                 nu=0.05).fit(
                                     self.scaler.transform(X_aug))
        self.threshold = float(np.percentile(self.scores(Xval), 95))
        self.n_train_augmented = int(len(X_aug))
        return self

    def scores(self, X):
        return -self.model.score_samples(self.scaler.transform(X))


def run_models(d: dict):
    """Returns (results, primary_test_scores) keyed by model name.

    Robustness AUC/FAR per scenario are computed while each fitted
    detector is in hand; per-id AUCs at 0 dB and under random gain
    are kept for paired significance.
    """
    y_all = d["label"].astype(int)
    # One fixed set of random-gain draws per machine-id, reused for
    # every model so robustness comparisons are paired on identical
    # shifts (seed 42, drawn before any model is fit).
    rng_fixed = np.random.default_rng(42)
    random_gains = {}
    for machine in MACHINES:
        for mid in IDS:
            _, _, te, _ = splits(d, machine, mid)
            random_gains[f"{machine}_{mid}"] = rng_fixed.uniform(
                -6, 6, len(te))
    results, test_scores = {}, {}
    for name, (block, n_mel, gains, scaler_aug) in MODELS.items():
        X = block_matrix(d, block)
        rng_aug = np.random.default_rng(42)
        per_id, ys, preds, full_aucs = {}, [], [], []
        scen_aucs = {s: [] for s in SCENARIOS}
        scen_far = {s: [] for s in SCENARIOS}
        test_scores[name] = {}
        for machine in MACHINES:
            for mid in IDS:
                key = f"{machine}_{mid}"
                tr, va, te, te_full = splits(d, machine, mid)
                det = AugDetector(gains, n_mel, scaler_aug,
                                  rng_aug).fit(X[tr], X[va])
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
                         else scenario_gains(scen, len(te), None))
                    if name.startswith("gn"):
                        s_shift = s  # invariant by construction
                    else:
                        s_shift = det.scores(
                            shift_pooled_gain(X[te], g, n_mel))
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
            "block": block, "n_mel": n_mel,
            "augmentation_gains_db": gains,
            "scaler_fit_on_augmented": scaler_aug,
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
        for baseline in ["raw64", "gn64"]:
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
    plt.figure(figsize=(11, 4.5))
    plt.bar(x - 0.2, [results[n]["mean_auc"] for n in names], 0.4,
            label="0 dB (calibrated)")
    plt.bar(x + 0.2, [results[n]["gain_robustness_mean_auc"]
                      ["random_uniform_-6_to_+6dB"] for n in names],
            0.4, label="random -6..+6 dB test gain")
    plt.axhline(0.5, ls="--", color="grey")
    plt.ylabel("Mean AUC over 16 machine-ids")
    plt.ylim(0.3, 1.0)
    plt.title("Paper v5: gain augmentation, calibrated vs random gain")
    plt.xticks(x, names, rotation=25, ha="right")
    plt.legend(); plt.tight_layout()
    plt.savefig(FIG / "models_v5.png", dpi=200); plt.close()

    scen = ["-12dB", "-6dB", "-3dB", "+3dB", "+6dB", "+12dB"]
    plt.figure(figsize=(9, 4.5))
    for name in ["raw64", "aug3_64", "aug6_64", "aug12_64", "gn64",
                 "aug6_128"]:
        pts = results[name]["gain_robustness_mean_auc"]
        xs = ["-12", "-6", "-3", "0", "+3", "+6", "+12"]
        ys = [pts["-12dB"], pts["-6dB"], pts["-3dB"],
              results[name]["mean_auc"], pts["+3dB"], pts["+6dB"],
              pts["+12dB"]]
        plt.plot(xs, ys, "o-", label=name)
    plt.axhline(0.5, ls="--", color="grey")
    plt.xlabel("Test-only gain shift (dB), training unchanged")
    plt.ylabel("Mean AUC over 16 machine-ids")
    plt.title("Gain robustness v5: augmentation width vs shift")
    plt.legend(fontsize=8); plt.tight_layout()
    plt.savefig(FIG / "gain_robustness_v5.png", dpi=200); plt.close()

    width = [("raw64\n(no aug)", 0), ("aug3_64", 3), ("aug6_64", 6),
             ("aug12_64", 12)]
    plt.figure(figsize=(7, 4.5))
    plt.plot([w for _, w in width],
             [results[n.split("\n")[0]]["mean_auc"] for n, _ in width],
             "o-", label="0 dB")
    plt.plot([w for _, w in width],
             [results[n.split("\n")[0]]["gain_robustness_mean_auc"]
              ["random_uniform_-6_to_+6dB"] for n, _ in width],
             "o-", label="random -6..+6 dB")
    plt.axhline(results["gn64"]["mean_auc"], ls="--", color="grey",
                label="gn64 (level deleted)")
    plt.xlabel("Augmentation half-width (dB)")
    plt.ylabel("Mean AUC over 16 machine-ids")
    plt.title("Tolerance width trade-off v5")
    plt.legend(); plt.tight_layout()
    plt.savefig(FIG / "tolerance_width_v5.png", dpi=200); plt.close()


if __name__ == "__main__":
    d = get_data()
    print("data", {k: v.shape for k, v in d.items()
                   if k.startswith("X_")}, flush=True)
    results, test_scores = run_models(d)
    sig = run_significance(results)
    figures(results)
    np.savez_compressed(
        ROOT / "reports" / "scores_v5.npz",
        **{f"{name}|{key}": s for name, per in test_scores.items()
           for key, s in per.items()})
    report = {
        "dataset": ("DCASE 2020 Task2 dev derived from MIMII "
                    "(Zenodo 3678171 / 3384388, CC BY-SA 4.0); "
                    "fan+pump+slider+valve, ids 00/02/04/06, ALL "
                    f"train/test clips, {int(len(d['label']))} clips "
                    "(same feature cache as v4)"),
        "protocol": ("per machine-id OneClassSVM, normal-only, full "
                     "train (384-918/id before augmentation); "
                     "validation = train-pool[150:200] unaugmented, "
                     "threshold 95th pct validation-normal; primary "
                     "test = first 50 normal + 50 anomaly per id, "
                     "identical clips to v3/v4; full-test mean AUC "
                     "secondary; gain augmentation exact on pooled "
                     "embeddings (mean/p95 blocks shift by 2*ln(g), "
                     "std/delta invariant); scaler fit on augmented "
                     "train except aug6_64_scalerorig ablation; "
                     "robustness analytic transforms, gn invariant "
                     "by construction (empirically verified in v4); "
                     "random-gain draws per machine-id from seed 42, "
                     "fixed before results, not identical draws to "
                     "v4's single-generator sequence"),
        "models": results,
        "significance": sig,
        "notes": ("Augmentation widths were named as the next "
                  "experiment in v4 before v5 was run; primary test "
                  "clips are the v3/v4 test clips, so v5 is a "
                  "same-test comparison, not a fresh held-out "
                  "confirmation. Full-test AUC uses clips beyond "
                  "the first 50/50. No acceptance or SOTA claim.")}
    (ROOT / "reports" / "metrics_v5.json").write_text(
        json.dumps(report, indent=2))
    print("wrote reports/metrics_v5.json, scores_v5.npz, figures")
