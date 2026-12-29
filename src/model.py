"""IsolationForest anomaly detector trained on normal clips only.

This mirrors real predictive-maintenance setups, where labelled fault
recordings are scarce: the model learns what a healthy machine sounds
like and flags anything that deviates. The decision threshold is the
95th percentile of anomaly scores on held-out normal validation clips,
so the expected false-alarm rate on healthy machines is ~5%.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from features import extract_features


class AnomalyDetector:
    def __init__(self, contamination: float = 0.05, random_state: int = 42):
        self.scaler = StandardScaler()
        self.forest = IsolationForest(
            n_estimators=300, contamination=contamination,
            random_state=random_state, n_jobs=-1)
        self.threshold: float | None = None

    def fit(self, normal_clips: list[np.ndarray],
            validation_clips: list[np.ndarray], sr: int = 16_000):
        x_train = np.array([extract_features(c, sr) for c in normal_clips])
        self.forest.fit(self.scaler.fit_transform(x_train))
        val_scores = self.anomaly_scores(validation_clips, sr)
        self.threshold = float(np.percentile(val_scores, 95))
        return self

    def anomaly_scores(self, clips: list[np.ndarray],
                       sr: int = 16_000) -> np.ndarray:
        """Higher = more anomalous."""
        x = np.array([extract_features(c, sr) for c in clips])
        return -self.forest.score_samples(self.scaler.transform(x))

    def predict(self, clips: list[np.ndarray], sr: int = 16_000) -> np.ndarray:
        if self.threshold is None:
            raise RuntimeError("detector is not fitted")
        return (self.anomaly_scores(clips, sr) > self.threshold).astype(int)

    def save(self, path: str | Path) -> None:
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path: str | Path) -> "AnomalyDetector":
        with open(path, "rb") as fh:
            return pickle.load(fh)
