"""Blind listening test logic, shared by the Streamlit app and tests.

The listener hears clips with labels hidden, guesses normal/anomaly for
each, and is scored against ground truth and against the model.
"""
from __future__ import annotations

import numpy as np

from synth import generate_dataset


def make_quiz(n_clips: int = 10, seed: int | None = None) -> list[dict]:
    """Balanced quiz: half normal, half anomalous, order shuffled."""
    rng = np.random.default_rng(seed)
    quiz_seed = int(rng.integers(0, 1_000_000))
    clips = generate_dataset(n_normal=n_clips // 2,
                             n_anomaly=n_clips - n_clips // 2,
                             seed=quiz_seed)
    for clip in clips:
        clip["guess"] = None
    return clips


def score_quiz(clips: list[dict], model_predictions: list[int]) -> dict:
    """Compare listener guesses and model predictions to ground truth."""
    answered = [c for c in clips if c.get("guess") is not None]
    if not answered:
        return {"answered": 0, "human_accuracy": None, "model_accuracy": None}
    human_correct = sum(c["guess"] == c["label"] for c in answered)
    model_correct = sum(
        int(p) == c["label"]
        for c, p in zip(clips, model_predictions) if c.get("guess") is not None)
    return {
        "answered": len(answered),
        "human_correct": human_correct,
        "human_accuracy": human_correct / len(answered),
        "model_correct": model_correct,
        "model_accuracy": model_correct / len(answered),
    }
