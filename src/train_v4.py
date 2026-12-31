"""Paper v4: gain-normalised log-mel pooling + full training set.

V3 found pooled log-mel (0.7884) and pool+delta (0.7974) beat v1 clip
features (0.7671) in point estimate, 3 RMS level features beat
everything (0.8423) but collapse under a test-only gain change, and
log-mel pooling was still improving at 150 train clips/id. V4 runs
the two named next steps:

1. Gain-normalised log-mel: per-clip level removal before pooling
   (mode="clip", one scalar) and per-frame spectral-shape only
   (mode="frame"), at 64 mel bands, plus 128-band raw/gain-normalised
   pool+delta. Gain adds a constant to log-mel, so these are exactly
   gain-invariant up to the energy floor; verified empirically by
   scaling test waveforms, not just analytically.
2. Fuller clips: every train normal clip per machine-id
   (434-968/id, 13,119 total) and every test clip, from
   src/download_mimii_v4.py.

Protocol keeps v3 comparability: validation is the same clips
(train-pool positions 150:200 per id, threshold = 95th percentile),
primary test is the same first 50 normal + 50 anomaly per id, and
full-train models train on all other train clips (pool minus the
validation segment). Secondary metric: AUC on the full test set
(100 normal + 89-407 anomaly per id). Also: same models at the v3
150-clip scale, learning curve 150/300/full, gain robustness
-6..+6 dB, paired significance vs raw pool+delta full-train with
Holm correction. OneClassSVM throughout (v3 detector).

Outputs: reports/metrics_v4.json, reports/scores_v4.npz (gitignored),
reports/figures/*_v4.png. Feature cache: reports/features_v4.npz.
"""
from __future__ import annotations

import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

sys.path.insert(0, str(Path(__file__).parent))
from features import extract_features  # noqa: E402
from logmel import (gain_normalised_frames, logmel_frames,  # noqa: E402
                    pooled_delta_embedding)
from stats import (auc_bootstrap_ci, bootstrap_mean_ci,  # noqa: E402
                   holm_correction, paired_comparison)
from train_v3 import ClipDetector, evaluate, load_wav  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "reports" / "features_v4.npz"
FIG = ROOT / "reports" / "figures"
MACHINES = ["fan", "pump", "slider", "valve"]
IDS = ["00", "02", "04", "06"]

# Feature matrices in the cache. pool/gn/fn are pool+delta embeddings
# (mean/std/p95/delta per band): 256-d at 64 mel, 512-d at 128 mel.
BLOCKS = {
    "v1": ("X_clip", list(range(0, 83))),
    "rms": ("X_clip", list(range(74, 77))),
    "logmel_pool": ("X_pool64", list(range(0, 192))),
    "logmel_pool_delta": ("X_pool64", list(range(0, 256))),
    "gn_logmel_pool": ("X_gn64", list(range(0, 192))),
    "gn_logmel_pool_delta": ("X_gn64", list(range(0, 256))),
    "fn_logmel_pool_delta": ("X_fn64", list(range(0, 256))),
    "logmel128_pool_delta": ("X_pool128", list(range(0, 512))),
    "gn_logmel128_pool_delta": ("X_gn128", list(range(0, 512))),
}
MODELS = list(BLOCKS)  # all OneClassSVM


def featurise(path: str) -> dict:
    x = load_wav(Path(path))
    f64 = logmel_frames(x, n_mel=64)
    f128 = logmel_frames(x, n_mel=128)
    return {
        "X_clip": extract_features(x).astype(np.float64),
        "X_pool64": pooled_delta_embedding(f64),
        "X_gn64": pooled_delta_embedding(gain_normalised_frames(f64)),
        "X_fn64": pooled_delta_embedding(
            gain_normalised_frames(f64, "frame")),
        "X_pool128": pooled_delta_embedding(f128),
        "X_gn128": pooled_delta_embedding(gain_normalised_frames(f128)),
    }


def get_data() -> dict:
    rows = list(csv.DictReader(open(ROOT / "data_mimii" / "metadata_v4.csv")))
    if CACHE.exists():
        d = np.load(CACHE, allow_pickle=False)
        if len(d["label"]) == len(rows):
            return {k: d[k] for k in d.files}
    paths = [str(ROOT / "data_mimii" / r["path"]) for r in rows]
    with ProcessPoolExecutor(max_workers=4) as ex:
        feats = list(ex.map(featurise, paths, chunksize=16))
    data = {k: np.array([f[k] for f in feats]) for k in feats[0]}
    for k in rows[0]:
        data[k] = np.array([r[k] for r in rows])
    np.savez_compressed(CACHE, **data)
    print("cached", {k: v.shape for k, v in data.items()
                     if k.startswith("X_")}, flush=True)
    return data


def block_matrix(d: dict, name: str) -> np.ndarray:
    src, cols = BLOCKS[name]
    return d[src][:, cols]


def splits(d: dict, machine: str, mid: str, n_train: int | None = None):
    """(train, val, test_primary, test_full) index arrays.

    Val = train-pool[150:200] and primary test = first 50/50, exactly
    the v3 clips. n_train=None means full: every train clip except
    the validation segment. n_train=150 is the v3 scale; intermediate
    sizes extend past the validation segment.
    """
    base = (d["machine"] == machine) & (d["machine_id"] == mid)
    pool = np.where(base & (d["split"] == "train"))[0]
    val = pool[150:200]
    rest = np.concatenate([pool[:150], pool[200:]])
    train = rest if n_train is None else rest[:n_train]
    test = np.where(base & (d["split"] == "test"))[0]
    y = d["label"].astype(int)
    primary = np.concatenate([test[y[test] == 0][:50],
                              test[y[test] == 1][:50]])
    return train, val, primary, test


def run_models(d: dict, n_train: int | None = None,
               models: list[str] = MODELS):
    """Returns (results, primary_test_scores, fitted) keyed by model."""
    y_all = d["label"].astype(int)
    results, test_scores, fitted = {}, {}, {}
    for name in models:
        X = block_matrix(d, name)
        per_id, ys, preds, full_aucs = {}, [], [], []
        test_scores[name], fitted[name] = {}, {}
        for machine in MACHINES:
            for mid in IDS:
                key = f"{machine}_{mid}"
                tr, va, te, te_full = splits(d, machine, mid, n_train)
                det = ClipDetector("oneclass_svm").fit(X[tr], X[va])
                s = det.scores(X[te])
                per_id[key] = evaluate(y_all[te], s, det.threshold)
                per_id[key]["auc_ci95"] = auc_bootstrap_ci(
                    y_all[te], s)["ci95"]
                per_id[key]["n_train"] = int(len(tr))
                full_aucs.append(roc_auc_score(
                    y_all[te_full], det.scores(X[te_full])))
                per_id[key]["full_test_auc"] = float(full_aucs[-1])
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
            "full_test_mean_auc": float(np.mean(full_aucs)),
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
        print(name, "n_train", n_train, "meanAUC",
              round(results[name]["mean_auc"], 4), "fullTest",
              round(results[name]["full_test_mean_auc"], 4),
              {m: round(v, 3) for m, v in
               results[name]["per_machine_mean_auc"].items()}, flush=True)
    return results, test_scores, fitted


def gain_transform(name: str, X: np.ndarray, gains_db: np.ndarray):
    """Analytic feature transform for per-clip test gain (as v3).

    Gain-normalised blocks are invariant by construction and handled
    empirically instead (run_empirical_gain).
    """
    g = 10 ** (gains_db / 20.0)
    X = X.copy().astype(np.float64)
    if name == "rms":
        X *= g[:, None]
    elif name in ("logmel_pool", "logmel_pool_delta"):
        shift = 2 * np.log(g)
        X[:, :64] += shift[:, None]
        X[:, 128:192] += shift[:, None]
    elif name == "v1":
        X[:, 0] += 2 * np.log(g) * np.sqrt(26)
        X[:, 74:77] *= g[:, None]
    else:
        raise ValueError(name)
    return X


def run_gain_robustness(d: dict, fitted: dict) -> dict:
    y_all = d["label"].astype(int)
    rng = np.random.default_rng(42)
    scenarios = {"-6dB": lambda n: np.full(n, -6.0),
                 "-3dB": lambda n: np.full(n, -3.0),
                 "+3dB": lambda n: np.full(n, 3.0),
                 "+6dB": lambda n: np.full(n, 6.0),
                 "random_uniform_-6_to_+6dB":
                     lambda n: rng.uniform(-6, 6, n)}
    out = {}
    for name in ["rms", "v1", "logmel_pool_delta"]:
        X = block_matrix(d, name)
        out[name] = {}
        for scen, make_gains in scenarios.items():
            aucs = []
            for machine in MACHINES:
                for mid in IDS:
                    _, _, te, _ = splits(d, machine, mid)
                    Xt = gain_transform(name, X[te], make_gains(len(te)))
                    s = fitted[name][f"{machine}_{mid}"].scores(Xt)
                    aucs.append(roc_auc_score(y_all[te], s))
            out[name][scen] = float(np.mean(aucs))
            print("gain", name, scen, round(np.mean(aucs), 4), flush=True)
    return out


def _scaled_gn_features(job: tuple) -> tuple[np.ndarray, np.ndarray]:
    path, gain_db = job
    x = load_wav(Path(path)) * (10 ** (gain_db / 20.0))
    frames = logmel_frames(x, n_mel=64)
    return (pooled_delta_embedding(gain_normalised_frames(frames)),
            pooled_delta_embedding(gain_normalised_frames(frames, "frame")))


def run_empirical_gain(d: dict, fitted: dict) -> dict:
    """Waveform-level gain check for the normalised models.

    Scales primary-test waveforms, recomputes features from scratch,
    and rescores with the full-train models. Any AUC movement is the
    energy-floor effect, since the representation is analytically
    invariant.
    """
    y_all = d["label"].astype(int)
    rng = np.random.default_rng(42)
    scenarios = {"-6dB": lambda n: np.full(n, -6.0),
                 "+6dB": lambda n: np.full(n, 6.0),
                 "random_uniform_-6_to_+6dB":
                     lambda n: rng.uniform(-6, 6, n)}
    out = {"gn_logmel_pool_delta": {}, "fn_logmel_pool_delta": {}}
    for scen, make_gains in scenarios.items():
        aucs = {k: [] for k in out}
        for machine in MACHINES:
            for mid in IDS:
                _, _, te, _ = splits(d, machine, mid)
                jobs = [(str(ROOT / "data_mimii" / d["path"][i]), g)
                        for i, g in zip(te, make_gains(len(te)))]
                with ProcessPoolExecutor(max_workers=4) as ex:
                    feats = list(ex.map(_scaled_gn_features, jobs,
                                        chunksize=16))
                for idx, name in enumerate(out):
                    X = np.array([f[idx] for f in feats])
                    s = fitted[name][f"{machine}_{mid}"].scores(X)
                    aucs[name].append(roc_auc_score(y_all[te], s))
        for name in out:
            out[name][scen] = float(np.mean(aucs[name]))
            print("empirical gain", name, scen,
                  round(out[name][scen], 4), flush=True)
    return out


def run_learning_curve(d: dict) -> dict:
    y_all = d["label"].astype(int)
    out = {}
    for name in ["logmel_pool_delta", "gn_logmel_pool_delta", "rms"]:
        X = block_matrix(d, name)
        out[name] = {}
        for n_train in [150, 300, None]:
            aucs, actual = [], []
            for machine in MACHINES:
                for mid in IDS:
                    tr, va, te, _ = splits(d, machine, mid, n_train)
                    det = ClipDetector("oneclass_svm").fit(X[tr], X[va])
                    aucs.append(roc_auc_score(y_all[te], det.scores(X[te])))
                    actual.append(len(tr))
            label = "full" if n_train is None else str(n_train)
            out[name][label] = {
                "mean_auc": float(np.mean(aucs)),
                "ci95_over_machine_ids": bootstrap_mean_ci(
                    np.array(aucs))["ci95"],
                "n_train_per_id_min": int(min(actual)),
                "n_train_per_id_max": int(max(actual))}
            print("curve", name, label, round(np.mean(aucs), 4),
                  flush=True)
    return out


def run_significance(results: dict, baseline: str) -> dict:
    def aucs(name):
        return np.array([results[name]["per_machine_id"][f"{m}_{i}"]
                         ["roc_auc"] for m in MACHINES for i in IDS])
    comps, raw_p = {}, {}
    for name in results:
        if name == baseline:
            continue
        comps[name] = paired_comparison(aucs(name), aucs(baseline))
        raw_p[name] = comps[name]["wilcoxon_p"]
    for name, p_adj in holm_correction(raw_p).items():
        comps[name]["wilcoxon_p_holm"] = p_adj
    return {"baseline": baseline, "comparisons_vs_baseline": comps}


def figures(results: dict, curve: dict, gain: dict,
            empirical: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)

    names = list(results)
    means = [results[n]["mean_auc"] for n in names]
    cis = [results[n]["mean_auc_ci95_over_machine_ids"] for n in names]
    err = [[m - lo for m, (lo, _) in zip(means, cis)],
           [hi - m for m, (_, hi) in zip(means, cis)]]
    plt.figure(figsize=(10, 4.5))
    plt.bar(names, means, yerr=err, capsize=3)
    plt.axhline(0.5, ls="--", color="grey")
    plt.ylabel("Mean AUC over 16 machine-ids (95% CI)")
    plt.ylim(0.3, 1.0)
    plt.title("Paper v4: gain-normalised log-mel, full train set")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout(); plt.savefig(FIG / "models_v4.png", dpi=200)
    plt.close()

    plt.figure(figsize=(7, 4.5))
    for name, pts in curve.items():
        xs = [150, 300, 850]
        plt.plot(xs, [pts[k]["mean_auc"] for k in ("150", "300", "full")],
                 "o-", label=name)
    plt.xlabel("Normal training clips per machine-id (full = 384-918)")
    plt.ylabel("Mean AUC over 16 machine-ids")
    plt.title("Learning curve to full train set")
    plt.legend(); plt.tight_layout()
    plt.savefig(FIG / "learning_curve_v4.png", dpi=200); plt.close()

    plt.figure(figsize=(8, 4.5))
    scen = ["-6dB", "-3dB", "+3dB", "+6dB", "random_uniform_-6_to_+6dB"]
    for name, pts in gain.items():
        plt.plot(["0dB"] + scen,
                 [results[name]["mean_auc"]] + [pts[s] for s in scen],
                 "o-", label=name)
    for name, pts in empirical.items():
        xs = ["0dB", "-6dB", "+6dB", "random_uniform_-6_to_+6dB"]
        plt.plot(xs, [results[name]["mean_auc"]]
                 + [pts[s] for s in xs[1:]], "o--", label=name)
    plt.axhline(0.5, ls="--", color="grey")
    plt.ylabel("Mean AUC over 16 machine-ids")
    plt.title("Gain robustness v4: test clips scaled, training unchanged")
    plt.xticks(rotation=20, ha="right"); plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG / "gain_robustness_v4.png", dpi=200)
    plt.close()


if __name__ == "__main__":
    d = get_data()
    print("data", {k: v.shape for k, v in d.items()
                   if k.startswith("X_")}, flush=True)
    results, test_scores, fitted = run_models(d)          # full train
    results_150, _, _ = run_models(d, n_train=150)        # v3 scale
    curve = run_learning_curve(d)
    gain = run_gain_robustness(d, fitted)
    empirical = run_empirical_gain(d, fitted)
    sig = run_significance(results, "logmel_pool_delta")
    figures(results, curve, gain, empirical)
    np.savez_compressed(
        ROOT / "reports" / "scores_v4.npz",
        **{f"{name}|{key}": s for name, per in test_scores.items()
           for key, s in per.items()})
    n_clips = int(len(d["label"]))
    report = {
        "dataset": ("DCASE 2020 Task2 dev derived from MIMII "
                    "(Zenodo 3678171 / 3384388, CC BY-SA 4.0); "
                    "fan+pump+slider+valve, ids 00/02/04/06, ALL "
                    f"train/test clips, {n_clips} clips"),
        "protocol": ("per machine-id OneClassSVM, normal-only; "
                     "validation = train-pool[150:200] and primary "
                     "test = first 50 normal + 50 anomaly per id, "
                     "identical clips to v3; full train = all other "
                     "train clips (384-918/id); threshold 95th pct "
                     "validation-normal; mean AUC over 16 machine-ids "
                     "primary, full-test mean AUC secondary"),
        "models_full_train": results,
        "models_150_train": {
            k: {kk: v[kk] for kk in
                ("mean_auc", "mean_auc_ci95_over_machine_ids",
                 "full_test_mean_auc", "per_machine_mean_auc")}
            for k, v in results_150.items()},
        "learning_curve_oneclass_svm": curve,
        "gain_robustness_mean_auc_analytic": gain,
        "gain_robustness_mean_auc_empirical_waveform": empirical,
        "significance": sig,
        "notes": ("Gain-normalised variants were named as the next "
                  "experiment in v3 before v4 data was downloaded; "
                  "primary test clips are the v3 test clips, so v4 "
                  "is a same-test comparison, not a fresh held-out "
                  "confirmation. Full-test AUC uses clips never used "
                  "for model selection in v2/v3 beyond the first "
                  "50/50. No acceptance or SOTA claim.")}
    (ROOT / "reports" / "metrics_v4.json").write_text(
        json.dumps(report, indent=2))
    print("wrote reports/metrics_v4.json, scores_v4.npz, figures")
