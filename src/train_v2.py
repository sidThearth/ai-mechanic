"""Paper v2 experiments.

1. MIMII/DCASE2020-dev subset (fan+pump, ids 00/02): per machine-id
   models trained on normal only. Models: IsolationForest,
   OneClassSVM, MLP autoencoder. Feature sets: v1 (83), v1+periodicity
   (97). Threshold = 95th percentile of validation-normal scores.
2. Ablation (IsolationForest): MFCC / spectral / time / periodicity /
   v1 / v1+periodicity.
3. Synthetic imbalance re-check: v1 vs v1+periodicity (does the fix
   actually fix the v1 failure?).

Features are cached in reports/features_v2.npz. Outputs:
reports/metrics_v2.json, reports/figures/*.png
"""
from __future__ import annotations

import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

sys.path.insert(0, str(Path(__file__).parent))
from features import extract_features  # noqa: E402
from periodicity import periodicity_features  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "reports" / "features_v2.npz"
FIG = ROOT / "reports" / "figures"

# v1 layout: MFCC mean/std 26 + delta 26 | spectral 22 | time 9 = 83
GROUPS = {"mfcc": list(range(0, 52)), "spectral": list(range(52, 74)),
          "time": list(range(74, 83)), "periodicity": list(range(83, 97)),
          "v1": list(range(0, 83)), "v1+periodicity": list(range(0, 97))}


def load_wav(path: Path) -> np.ndarray:
    sr, x = wavfile.read(path)
    assert sr == 16_000, (path, sr)
    return x.astype(np.float64) / 32768.0


def featurise(path: str) -> np.ndarray:
    x = load_wav(Path(path))
    return np.concatenate([extract_features(x), periodicity_features(x)])


def build_cache() -> dict:
    rows = list(csv.DictReader(open(ROOT / "data_mimii" / "metadata.csv")))
    paths = [str(ROOT / "data_mimii" / r["path"]) for r in rows]
    with ProcessPoolExecutor(max_workers=2) as ex:
        X = np.array(list(ex.map(featurise, paths, chunksize=8)))
    meta = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    np.savez_compressed(CACHE, X=X, **meta)
    print("cached", X.shape)
    return {"X": X, **meta}


def get_data() -> dict:
    if CACHE.exists():
        d = np.load(CACHE, allow_pickle=False)
        return {k: d[k] for k in d.files}
    return build_cache()


class Detector:
    """One-class detector; higher score = more anomalous."""

    def __init__(self, kind: str):
        self.kind = kind
        self.scaler = StandardScaler()

    def fit(self, Xtr: np.ndarray, Xval: np.ndarray):
        Z = self.scaler.fit_transform(Xtr)
        if self.kind == "isolation_forest":
            self.model = IsolationForest(n_estimators=300, contamination=0.05,
                                         random_state=42, n_jobs=2).fit(Z)
        elif self.kind == "oneclass_svm":
            self.model = OneClassSVM(kernel="rbf", gamma="scale",
                                     nu=0.05).fit(Z)
        elif self.kind == "autoencoder":
            self.model = MLPRegressor(hidden_layer_sizes=(32, 8, 32),
                                      activation="relu", solver="adam",
                                      alpha=1e-4, max_iter=500,
                                      random_state=42).fit(Z, Z)
        else:
            raise ValueError(self.kind)
        self.threshold = float(np.percentile(self.scores(Xval), 95))
        return self

    def scores(self, X: np.ndarray) -> np.ndarray:
        Z = self.scaler.transform(X)
        if self.kind == "autoencoder":
            return ((Z - self.model.predict(Z)) ** 2).mean(axis=1)
        return -self.model.score_samples(Z)


def evaluate(y: np.ndarray, scores: np.ndarray, thr: float) -> dict:
    pred = (scores > thr).astype(int)
    return {"roc_auc": float(roc_auc_score(y, scores)),
            "accuracy": float(accuracy_score(y, pred)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "false_alarm_rate": float(pred[y == 0].mean()),
            "confusion_matrix": confusion_matrix(y, pred).tolist(),
            "n_test": int(len(y)), "n_anomaly": int(y.sum())}


def run_mimii(d: dict) -> tuple[dict, dict]:
    X, y = d["X"], d["label"].astype(int)
    results, roc_data = {}, {}
    for kind in ["isolation_forest", "oneclass_svm", "autoencoder"]:
        for feat in ["v1", "v1+periodicity"]:
            cols = GROUPS[feat]
            per_id, ys, ss, preds = {}, [], [], []
            for machine in ["fan", "pump"]:
                for mid in ["00", "02"]:
                    base = (d["machine"] == machine) & (d["machine_id"] == mid)
                    tr = np.where(base & (d["split"] == "train"))[0]
                    train_idx, val_idx = tr[:100], tr[100:150]
                    test_idx = np.where(base & (d["split"] == "test"))[0]
                    det = Detector(kind).fit(X[train_idx][:, cols],
                                             X[val_idx][:, cols])
                    s = det.scores(X[test_idx][:, cols])
                    per_id[f"{machine}_{mid}"] = evaluate(
                        y[test_idx], s, det.threshold)
                    ys.append(y[test_idx]); ss.append(s)
                    preds.append((s > det.threshold).astype(int))
                    if kind == "isolation_forest" and feat == "v1+periodicity":
                        roc_data[f"{machine}_{mid}"] = (y[test_idx], s)
            y_all = np.concatenate(ys); p_all = np.concatenate(preds)
            results[f"{kind}|{feat}"] = {
                "per_machine_id": per_id,
                "mean_auc": float(np.mean([v["roc_auc"]
                                           for v in per_id.values()])),
                "pooled_threshold_metrics": {
                    "accuracy": float(accuracy_score(y_all, p_all)),
                    "precision": float(precision_score(y_all, p_all)),
                    "recall": float(recall_score(y_all, p_all)),
                    "f1": float(f1_score(y_all, p_all)),
                    "false_alarm_rate": float(p_all[y_all == 0].mean()),
                    "confusion_matrix":
                        confusion_matrix(y_all, p_all).tolist()}}
            print(kind, feat, "meanAUC",
                  round(results[f"{kind}|{feat}"]["mean_auc"], 4),
                  {k: round(v["roc_auc"], 3) for k, v in per_id.items()})
    return results, roc_data


def run_ablation(d: dict) -> dict:
    X, y = d["X"], d["label"].astype(int)
    out = {}
    for feat, cols in GROUPS.items():
        aucs = {}
        for machine in ["fan", "pump"]:
            for mid in ["00", "02"]:
                base = (d["machine"] == machine) & (d["machine_id"] == mid)
                tr = np.where(base & (d["split"] == "train"))[0]
                test_idx = np.where(base & (d["split"] == "test"))[0]
                det = Detector("isolation_forest").fit(
                    X[tr[:100]][:, cols], X[tr[100:150]][:, cols])
                s = det.scores(X[test_idx][:, cols])
                aucs[f"{machine}_{mid}"] = float(
                    roc_auc_score(y[test_idx], s))
        out[feat] = {"per_machine_id_auc": aucs,
                     "mean_auc": float(np.mean(list(aucs.values())))}
        print("ablation", feat, round(out[feat]["mean_auc"], 4))
    return out


def run_synthetic() -> dict:
    rows = list(csv.DictReader(open(ROOT / "data" / "metadata.csv")))
    paths = [str(ROOT / "data" / r["file"]) for r in rows]
    with ProcessPoolExecutor(max_workers=2) as ex:
        X = np.array(list(ex.map(featurise, paths, chunksize=8)))
    y = np.array([int(r["label"]) for r in rows])
    split = np.array([r["split"] for r in rows])
    fault = np.array([r["fault"] for r in rows])
    out = {}
    for feat in ["v1", "v1+periodicity", "periodicity"]:
        cols = GROUPS[feat]
        det = Detector("isolation_forest").fit(
            X[split == "train"][:, cols], X[split == "val"][:, cols])
        s = det.scores(X[split == "test"][:, cols])
        yt, ft = y[split == "test"], fault[split == "test"]
        pred = (s > det.threshold).astype(int)
        out[feat] = evaluate(yt, s, det.threshold)
        out[feat]["per_fault_recall"] = {
            f: {"n": int((ft == f).sum()),
                "recall": float(pred[ft == f].mean())}
            for f in sorted(set(ft)) if f != "normal"}
        print("synthetic", feat, round(out[feat]["roc_auc"], 4),
              {k: round(v["recall"], 3)
               for k, v in out[feat]["per_fault_recall"].items()})
    return out


def figures(roc_data: dict, ablation: dict, d: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(6, 5))
    for name, (y, s) in roc_data.items():
        fpr, tpr, _ = roc_curve(y, s)
        plt.plot(fpr, tpr, label=f"{name} AUC={roc_auc_score(y, s):.3f}")
    plt.plot([0, 1], [0, 1], "--", color="grey")
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title("MIMII subset ROC, IsolationForest v1+periodicity")
    plt.legend(); plt.tight_layout()
    plt.savefig(FIG / "roc_mimii.png", dpi=200); plt.close()

    names = list(ablation)
    plt.figure(figsize=(7, 4))
    plt.bar(names, [ablation[n]["mean_auc"] for n in names])
    plt.ylabel("Mean AUC (fan/pump x id 00/02)"); plt.ylim(0.4, 1.0)
    plt.title("Feature ablation, IsolationForest, MIMII subset")
    plt.xticks(rotation=20); plt.tight_layout()
    plt.savefig(FIG / "ablation.png", dpi=200); plt.close()

    # Spectrograms: first fan normal vs anomaly test clip.
    rows = list(csv.DictReader(open(ROOT / "data_mimii" / "metadata.csv")))
    picks = {}
    for r in rows:
        if r["machine"] == "fan" and r["split"] == "test":
            picks.setdefault(r["label"], r["path"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, (label, title) in zip(axes, [("0", "Fan normal"),
                                         ("1", "Fan anomaly")]):
        x = load_wav(ROOT / "data_mimii" / picks[label])
        ax.specgram(x, NFFT=1024, Fs=16_000, noverlap=512, cmap="magma")
        ax.set_title(title); ax.set_xlabel("Time (s)")
        ax.set_ylim(0, 8000)
    axes[0].set_ylabel("Frequency (Hz)")
    fig.tight_layout(); fig.savefig(FIG / "spectrogram_fan.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    d = get_data()
    print("data", d["X"].shape)
    mimii, roc_data = run_mimii(d)
    ablation = run_ablation(d)
    synthetic = run_synthetic()
    figures(roc_data, ablation, d)
    report = {
        "dataset": ("DCASE 2020 Task2 dev subset derived from MIMII "
                    "(Zenodo 3678171 / 3384388, CC BY-SA 4.0); fan+pump, "
                    "ids 00/02, first-N deterministic subset"),
        "protocol": ("per machine-id model, train 100 normal, "
                     "validation 50 normal, test 75 normal + 75 anomaly "
                     "per id; threshold 95th pct validation-normal"),
        "mimii_models": mimii, "ablation_isolation_forest": ablation,
        "synthetic_recheck": synthetic}
    (ROOT / "reports" / "metrics_v2.json").write_text(
        json.dumps(report, indent=2))
    print("wrote reports/metrics_v2.json and figures")
