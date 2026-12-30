"""Paper v3 experiments: frame-level log-mel vs clip-level features,
all MIMII machine types/ids, more training clips, significance stats,
and a gain-robustness probe of the level shortcut.

Dataset: data_mimii/metadata_v3.csv (src/download_mimii_v3.py).
Fan/pump/slider/valve x ids 00/02/04/06 (16 machine-ids), per id:
150 train normal + 50 validation normal (threshold) + 50 test normal
+ 50 test anomaly. Models are per machine-id, trained on normal only,
threshold = 95th percentile of validation-normal scores (as v2).

Models (feature set | detector):
  v1|isolation_forest     v2 original (83 clip-level features)
  v1|oneclass_svm         v2 best
  logmel_pool|oneclass_svm        64-band log-mel mean/std/p95 (192)
  logmel_pool_delta|oneclass_svm  + mean |delta| per band (256)
  logmel_frame_ae         DCASE-style: 5-frame context embeddings
                          (320) -> MLP autoencoder (128,32,128),
                          clip score = mean frame reconstruction MSE
  time|oneclass_svm       9 time features (rms/zcr/crest stats)
  rms|oneclass_svm        3 RMS features only (level-shortcut probe)
  logmel_pool+time|oneclass_svm   fusion

Also: learning curve (50/100/150 train clips) for v1/logmel_pool/rms
SVMs; gain robustness (test clips scaled by -6..+6 dB, exact analytic
feature transforms); paired significance vs v1|oneclass_svm with Holm
correction; bootstrap CIs over machine-ids and per-id test clips.

Outputs: reports/metrics_v3.json, reports/scores_v3.npz (gitignored),
reports/figures/*_v3.png. Feature cache: reports/features_v3.npz.
"""
from __future__ import annotations

import csv
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from sklearn.ensemble import IsolationForest

sys.path.insert(0, str(Path(__file__).parent))
from features import extract_features  # noqa: E402
from logmel import context_embeddings, logmel_frames, pooled_embedding  # noqa: E402
from periodicity import periodicity_features  # noqa: E402
from stats import (auc_bootstrap_ci, bootstrap_mean_ci,  # noqa: E402
                   holm_correction, paired_comparison)

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "reports" / "features_v3.npz"
FIG = ROOT / "reports" / "figures"
MACHINES = ["fan", "pump", "slider", "valve"]
IDS = ["00", "02", "04", "06"]
N_TRAIN, N_VAL = 150, 50

# Feature blocks inside the cached matrices.
# X_clip: v1 83 (mfcc 0:52, spectral 52:74, time 74:83; rms 74:77)
#         + periodicity 83:97.  X_pool: log-mel mean/std/p95/delta 256.
BLOCKS = {
    "v1": ("clip", list(range(0, 83))),
    "time": ("clip", list(range(74, 83))),
    "rms": ("clip", list(range(74, 77))),
    "logmel_pool": ("pool", list(range(0, 192))),
    "logmel_pool_delta": ("pool", list(range(0, 256))),
}
MODELS = ["v1|isolation_forest", "v1|oneclass_svm",
          "logmel_pool|oneclass_svm", "logmel_pool_delta|oneclass_svm",
          "logmel_frame_ae", "time|oneclass_svm", "rms|oneclass_svm",
          "logmel_pool+time|oneclass_svm"]


def load_wav(path: Path) -> np.ndarray:
    sr, x = wavfile.read(path)
    assert sr == 16_000, (path, sr)
    return x.astype(np.float64) / 32768.0


def featurise(path: str) -> tuple[np.ndarray, np.ndarray]:
    x = load_wav(Path(path))
    clip = np.concatenate([extract_features(x), periodicity_features(x)])
    frames = logmel_frames(x)
    pool = np.concatenate([pooled_embedding(frames),
                           np.abs(np.diff(frames, axis=0)).mean(axis=0)])
    return clip, pool.astype(np.float32)


def get_data() -> dict:
    rows = list(csv.DictReader(open(ROOT / "data_mimii" / "metadata_v3.csv")))
    if CACHE.exists():
        d = np.load(CACHE, allow_pickle=False)
        if len(d["label"]) == len(rows):
            return {k: d[k] for k in d.files}
    paths = [str(ROOT / "data_mimii" / r["path"]) for r in rows]
    with ProcessPoolExecutor(max_workers=4) as ex:
        feats = list(ex.map(featurise, paths, chunksize=16))
    data = {"X_clip": np.array([f[0] for f in feats]),
            "X_pool": np.array([f[1] for f in feats])}
    for k in rows[0]:
        data[k] = np.array([r[k] for r in rows])
    np.savez_compressed(CACHE, **data)
    print("cached", data["X_clip"].shape, data["X_pool"].shape, flush=True)
    return data


def block_matrix(d: dict, name: str) -> np.ndarray:
    if name == "logmel_pool+time":
        return np.concatenate([d["X_pool"][:, :192],
                               d["X_clip"][:, 74:83]], axis=1)
    src, cols = BLOCKS[name]
    return d["X_clip" if src == "clip" else "X_pool"][:, cols]


def splits(d: dict, machine: str, mid: str, n_train: int = N_TRAIN):
    base = (d["machine"] == machine) & (d["machine_id"] == mid)
    pool = np.where(base & (d["split"] == "train"))[0]
    test = np.where(base & (d["split"] == "test"))[0]
    return pool[:n_train], pool[N_TRAIN:N_TRAIN + N_VAL], test


class ClipDetector:
    """One-class detector on clip-level vectors; higher = anomalous."""

    def __init__(self, kind: str):
        self.kind = kind
        self.scaler = StandardScaler()

    def fit(self, Xtr, Xval):
        Z = self.scaler.fit_transform(Xtr)
        if self.kind == "isolation_forest":
            self.model = IsolationForest(
                n_estimators=300, contamination=0.05, random_state=42,
                n_jobs=2).fit(Z)
        elif self.kind == "oneclass_svm":
            self.model = OneClassSVM(kernel="rbf", gamma="scale",
                                     nu=0.05).fit(Z)
        else:
            raise ValueError(self.kind)
        self.threshold = float(np.percentile(self.scores(Xval), 95))
        return self

    def scores(self, X):
        return -self.model.score_samples(self.scaler.transform(X))


class FrameAE:
    """DCASE-style frame autoencoder on log-mel context embeddings."""

    def fit(self, train_paths, val_paths):
        Xtr = np.concatenate([context_embeddings(logmel_frames(load_wav(p)))
                              for p in train_paths])[::2]  # stride 2
        self.scaler = StandardScaler().fit(Xtr)
        Z = self.scaler.transform(Xtr)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # non-convergence is reported
            self.model = MLPRegressor(
                hidden_layer_sizes=(128, 32, 128), activation="relu",
                solver="adam", alpha=1e-4, max_iter=60,
                random_state=42).fit(Z, Z)
        self.n_iter = int(self.model.n_iter_)
        self.threshold = float(np.percentile(self.scores(val_paths), 95))
        return self

    def scores(self, paths):
        out = []
        for p in paths:
            Z = self.scaler.transform(
                context_embeddings(logmel_frames(load_wav(p))))
            out.append(((Z - self.model.predict(Z)) ** 2).mean())
        return np.array(out)


def evaluate(y, scores, thr) -> dict:
    pred = (scores > thr).astype(int)
    return {"roc_auc": float(roc_auc_score(y, scores)),
            "accuracy": float(accuracy_score(y, pred)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "false_alarm_rate": float(pred[y == 0].mean()),
            "confusion_matrix": confusion_matrix(y, pred).tolist(),
            "n_test": int(len(y)), "n_anomaly": int(y.sum())}


def run_models(d: dict) -> tuple[dict, dict, dict]:
    """Returns (results, test_scores, fitted) keyed by model name."""
    y_all = d["label"].astype(int)
    results, test_scores, fitted = {}, {}, {}
    for name in MODELS:
        per_id, ys, preds = {}, [], []
        test_scores[name], fitted[name] = {}, {}
        for machine in MACHINES:
            for mid in IDS:
                key = f"{machine}_{mid}"
                tr, va, te = splits(d, machine, mid)
                if name == "logmel_frame_ae":
                    paths = lambda idx: [ROOT / "data_mimii" / d["path"][i]
                                         for i in idx]  # noqa: E731
                    det = FrameAE().fit(paths(tr), paths(va))
                    s = det.scores(paths(te))
                else:
                    feat, kind = name.split("|")
                    X = block_matrix(d, feat)
                    det = ClipDetector(kind).fit(X[tr], X[va])
                    s = det.scores(X[te])
                per_id[key] = evaluate(y_all[te], s, det.threshold)
                per_id[key]["auc_ci95"] = auc_bootstrap_ci(
                    y_all[te], s)["ci95"]
                test_scores[name][key] = s
                fitted[name][key] = det
                ys.append(y_all[te])
                preds.append((s > det.threshold).astype(int))
        aucs = np.array([per_id[f"{m}_{i}"]["roc_auc"]
                         for m in MACHINES for i in IDS])
        y_cat, p_cat = np.concatenate(ys), np.concatenate(preds)
        results[name] = {
            "per_machine_id": per_id,
            "mean_auc": float(aucs.mean()),
            "mean_auc_ci95_over_machine_ids":
                bootstrap_mean_ci(aucs)["ci95"],
            "per_machine_mean_auc": {
                m: float(np.mean([per_id[f"{m}_{i}"]["roc_auc"]
                                  for i in IDS])) for m in MACHINES},
            "pooled_threshold_metrics": {
                "accuracy": float(accuracy_score(y_cat, p_cat)),
                "precision": float(precision_score(y_cat, p_cat)),
                "recall": float(recall_score(y_cat, p_cat)),
                "f1": float(f1_score(y_cat, p_cat)),
                "false_alarm_rate": float(p_cat[y_cat == 0].mean()),
                "confusion_matrix": confusion_matrix(y_cat, p_cat).tolist()}}
        print(name, "meanAUC", round(results[name]["mean_auc"], 4),
              {m: round(v, 3) for m, v in
               results[name]["per_machine_mean_auc"].items()}, flush=True)
    return results, test_scores, fitted


def run_learning_curve(d: dict) -> dict:
    y_all = d["label"].astype(int)
    out = {}
    for feat in ["v1", "logmel_pool", "rms"]:
        X = block_matrix(d, feat)
        out[feat] = {}
        for n_train in [50, 100, 150]:
            aucs = []
            for machine in MACHINES:
                for mid in IDS:
                    tr, va, te = splits(d, machine, mid, n_train)
                    det = ClipDetector("oneclass_svm").fit(X[tr], X[va])
                    aucs.append(roc_auc_score(y_all[te], det.scores(X[te])))
            out[feat][str(n_train)] = {
                "mean_auc": float(np.mean(aucs)),
                "ci95_over_machine_ids": bootstrap_mean_ci(
                    np.array(aucs))["ci95"]}
            print("curve", feat, n_train, round(np.mean(aucs), 4),
                  flush=True)
    return out


def gain_transform(feat: str, X: np.ndarray, gains_db: np.ndarray):
    """Exact feature transform for scaling test clips by per-clip gain.

    RMS features scale by g; zcr/crest/spectral/periodicity are
    gain-invariant; log-mel mean/p95 shift by 2*ln(g) (power), std and
    delta unchanged; MFCC c0 mean shifts by 2*ln(g)*sqrt(26) (DCT-II
    ortho of a constant), other MFCC stats unchanged.
    """
    g = 10 ** (gains_db / 20.0)
    X = X.copy().astype(np.float64)
    if feat == "rms":
        X *= g[:, None]
    elif feat == "time":
        X[:, :3] *= g[:, None]
    elif feat == "logmel_pool":
        shift = 2 * np.log(g)
        X[:, :64] += shift[:, None]          # mean
        X[:, 128:192] += shift[:, None]      # p95
    elif feat == "v1":
        X[:, 0] += 2 * np.log(g) * np.sqrt(26)   # MFCC c0 mean
        X[:, 74:77] *= g[:, None]                # rms block
    else:
        raise ValueError(feat)
    return X


def run_gain_robustness(d: dict, fitted: dict) -> dict:
    """AUC when test clips get a gain the training clips never had.

    A deployed microphone/gain change looks exactly like this. Models
    relying on absolute level should collapse; level-invariant ones
    should not move.
    """
    y_all = d["label"].astype(int)
    rng = np.random.default_rng(42)
    scenarios = {"-6dB": lambda n: np.full(n, -6.0),
                 "-3dB": lambda n: np.full(n, -3.0),
                 "+3dB": lambda n: np.full(n, 3.0),
                 "+6dB": lambda n: np.full(n, 6.0),
                 "random_uniform_-6_to_+6dB":
                     lambda n: rng.uniform(-6, 6, n)}
    out = {}
    for feat in ["rms", "time", "logmel_pool", "v1"]:
        name = f"{feat}|oneclass_svm"
        X = block_matrix(d, feat)
        out[name] = {}
        for scen, make_gains in scenarios.items():
            aucs = []
            for machine in MACHINES:
                for mid in IDS:
                    _, _, te = splits(d, machine, mid)
                    Xt = gain_transform(feat, X[te], make_gains(len(te)))
                    s = fitted[name][f"{machine}_{mid}"].scores(Xt)
                    aucs.append(roc_auc_score(y_all[te], s))
            out[name][scen] = float(np.mean(aucs))
            print("gain", name, scen, round(np.mean(aucs), 4), flush=True)
    return out


def run_significance(results: dict) -> dict:
    def aucs(name):
        return np.array([results[name]["per_machine_id"][f"{m}_{i}"]
                         ["roc_auc"] for m in MACHINES for i in IDS])
    base = "v1|oneclass_svm"
    comps, raw_p = {}, {}
    for name in MODELS:
        if name == base:
            continue
        comps[name] = paired_comparison(aucs(name), aucs(base))
        raw_p[name] = comps[name]["wilcoxon_p"]
    for name, p_adj in holm_correction(raw_p).items():
        comps[name]["wilcoxon_p_holm"] = p_adj
    return {"baseline": base, "comparisons_vs_baseline": comps}


def figures(results: dict, curve: dict, gain: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)

    names = list(results)
    means = [results[n]["mean_auc"] for n in names]
    cis = [results[n]["mean_auc_ci95_over_machine_ids"] for n in names]
    err = [[m - lo for m, (lo, _) in zip(means, cis)],
           [hi - m for m, (_, hi) in zip(means, cis)]]
    plt.figure(figsize=(9, 4.5))
    plt.bar(names, means, yerr=err, capsize=3)
    plt.axhline(0.5, ls="--", color="grey")
    plt.ylabel("Mean AUC over 16 machine-ids (95% CI)")
    plt.ylim(0.3, 1.0)
    plt.title("Paper v3: models on fan/pump/slider/valve x ids 00/02/04/06")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout(); plt.savefig(FIG / "models_v3.png", dpi=200)
    plt.close()

    plt.figure(figsize=(7, 4.5))
    for feat, pts in curve.items():
        xs = [int(k) for k in pts]
        plt.plot(xs, [pts[str(x)]["mean_auc"] for x in xs], "o-",
                 label=f"{feat}|oneclass_svm")
    plt.xlabel("Normal training clips per machine-id")
    plt.ylabel("Mean AUC over 16 machine-ids")
    plt.title("Learning curve: more normal training clips")
    plt.legend(); plt.tight_layout()
    plt.savefig(FIG / "learning_curve_v3.png", dpi=200); plt.close()

    plt.figure(figsize=(8, 4.5))
    scen = ["-6dB", "-3dB", "+3dB", "+6dB", "random_uniform_-6_to_+6dB"]
    for name, pts in gain.items():
        plt.plot(["0dB"] + scen,
                 [results[name]["mean_auc"]] + [pts[s] for s in scen],
                 "o-", label=name)
    plt.axhline(0.5, ls="--", color="grey")
    plt.ylabel("Mean AUC over 16 machine-ids")
    plt.title("Gain robustness: test clips scaled, training unchanged")
    plt.xticks(rotation=20, ha="right"); plt.legend()
    plt.tight_layout(); plt.savefig(FIG / "gain_robustness_v3.png", dpi=200)
    plt.close()


if __name__ == "__main__":
    d = get_data()
    print("data", d["X_clip"].shape, d["X_pool"].shape, flush=True)
    results, test_scores, fitted = run_models(d)
    curve = run_learning_curve(d)
    gain = run_gain_robustness(d, fitted)
    sig = run_significance(results)
    figures(results, curve, gain)
    np.savez_compressed(
        ROOT / "reports" / "scores_v3.npz",
        **{f"{name}|{key}": s for name, per in test_scores.items()
           for key, s in per.items()})
    report = {
        "dataset": ("DCASE 2020 Task2 dev subset derived from MIMII "
                    "(Zenodo 3678171 / 3384388, CC BY-SA 4.0); "
                    "fan+pump+slider+valve, ids 00/02/04/06, "
                    "deterministic first-N subset, 4800 clips"),
        "protocol": ("per machine-id model, train 150 normal, "
                     "validation 50 normal, test 50 normal + 50 anomaly "
                     "per id (16 ids); threshold 95th pct "
                     "validation-normal; mean AUC over machine-ids is "
                     "the primary metric"),
        "models": results,
        "learning_curve_oneclass_svm": curve,
        "gain_robustness_mean_auc": gain,
        "significance": sig,
        "notes": ("Model choices were informed by a prototype on the "
                  "v2 subset (fan/pump ids 00/02) before the expanded "
                  "v3 data was downloaded; v3 numbers are therefore "
                  "not a pristine held-out confirmation for the "
                  "prototype-selected variants (rms/time probes, "
                  "pool_delta). No acceptance or SOTA claim: DCASE "
                  "Task 2 is established and published AUCs are "
                  "higher. Angle remains the synthetic-to-real "
                  "failure story, now including the level shortcut.")}
    (ROOT / "reports" / "metrics_v3.json").write_text(
        json.dumps(report, indent=2))
    print("wrote reports/metrics_v3.json, scores_v3.npz, figures")
