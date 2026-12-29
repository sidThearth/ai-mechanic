"""Generate synthetic data, train the detector, evaluate, save artefacts.

Usage:  python src/train.py
Writes: data/*.wav + data/metadata.csv, models/detector.pkl,
        reports/metrics.json, reports/predictions.csv
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

sys.path.insert(0, str(Path(__file__).parent))
from model import AnomalyDetector          # noqa: E402
from synth import SAMPLE_RATE, generate_dataset  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SEED = 42


def save_wavs(clips: list[dict], split: str, writer) -> None:
    for i, clip in enumerate(clips):
        name = f"{split}_{i:03d}_{clip['fault']}.wav"
        wavfile.write(ROOT / "data" / name, SAMPLE_RATE,
                      (clip["waveform"] * 32767).astype(np.int16))
        writer.writerow({"file": name, "split": split,
                         "label": clip["label"], "fault": clip["fault"]})


def main() -> dict:
    for folder in ("data", "models", "reports"):
        (ROOT / folder).mkdir(exist_ok=True)

    train = generate_dataset(n_normal=240, n_anomaly=0, seed=SEED)
    val = generate_dataset(n_normal=80, n_anomaly=0, seed=SEED + 1)
    test = generate_dataset(n_normal=80, n_anomaly=80, seed=SEED + 2)

    with open(ROOT / "data" / "metadata.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["file", "split", "label", "fault"])
        writer.writeheader()
        for clips, split in ((train, "train"), (val, "val"), (test, "test")):
            save_wavs(clips, split, writer)

    detector = AnomalyDetector(random_state=SEED).fit(
        [c["waveform"] for c in train], [c["waveform"] for c in val])
    detector.save(ROOT / "models" / "detector.pkl")

    y_true = np.array([c["label"] for c in test])
    scores = detector.anomaly_scores([c["waveform"] for c in test])
    y_pred = (scores > detector.threshold).astype(int)

    per_fault = {}
    for fault in sorted({c["fault"] for c in test if c["label"] == 1}):
        mask = np.array([c["fault"] == fault for c in test])
        per_fault[fault] = {
            "n": int(mask.sum()),
            "recall": float(y_pred[mask].mean()),
        }

    metrics = {
        "dataset": "synthetic (see src/synth.py), no external data",
        "sample_rate_hz": SAMPLE_RATE,
        "clip_duration_s": 1.5,
        "train_normal_clips": len(train),
        "validation_normal_clips": len(val),
        "test_clips": len(test),
        "test_anomaly_clips": int(y_true.sum()),
        "threshold": detector.threshold,
        "threshold_rule": "95th percentile of validation-normal scores",
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "per_fault_recall": per_fault,
        "false_alarm_rate_on_test_normals": float(
            y_pred[y_true == 0].mean()),
    }
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(metrics, indent=2))

    with open(ROOT / "reports" / "predictions.csv", "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["index", "label", "fault", "score", "predicted"])
        for i, clip in enumerate(test):
            writer.writerow([i, clip["label"], clip["fault"],
                             f"{scores[i]:.4f}", int(y_pred[i])])

    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    main()
