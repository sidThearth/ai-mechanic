import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from blind_test import make_quiz, score_quiz          # noqa: E402
from features import FEATURE_DIM, extract_features, mfcc  # noqa: E402
from model import AnomalyDetector                     # noqa: E402
from synth import (FAULT_TYPES, SAMPLE_RATE, generate_clip,  # noqa: E402
                   generate_dataset)


def test_normal_clip_shape_and_range():
    wave, fault = generate_clip(0, np.random.default_rng(0))
    assert fault == "normal"
    assert wave.shape == (int(SAMPLE_RATE * 1.5),)
    assert np.abs(wave).max() <= 0.98


def test_anomaly_clip_has_known_fault():
    wave, fault = generate_clip(1, np.random.default_rng(1))
    assert fault in FAULT_TYPES
    assert np.all(np.isfinite(wave))


def test_generation_is_deterministic_per_seed():
    a, _ = generate_clip(1, np.random.default_rng(7))
    b, _ = generate_clip(1, np.random.default_rng(7))
    np.testing.assert_array_equal(a, b)


def test_loudness_does_not_separate_classes():
    normals = generate_dataset(30, 0, seed=10)
    anomalies = generate_dataset(0, 30, seed=11)
    rms = lambda clips: np.mean([np.sqrt(np.mean(c["waveform"] ** 2))
                                 for c in clips])
    assert abs(rms(normals) - rms(anomalies)) < 0.05


def test_mfcc_shape():
    wave, _ = generate_clip(0, np.random.default_rng(2))
    coeffs = mfcc(wave.astype(np.float64))
    assert coeffs.shape[1] == 13
    assert coeffs.shape[0] > 100


def test_feature_vector_fixed_dim_and_finite():
    for label in (0, 1):
        wave, _ = generate_clip(label, np.random.default_rng(3))
        feats = extract_features(wave)
        assert feats.shape == (FEATURE_DIM,)
        assert np.all(np.isfinite(feats))


def test_detector_learns_normal_vs_fault():
    train = generate_dataset(120, 0, seed=20)
    val = generate_dataset(40, 0, seed=21)
    test = generate_dataset(30, 30, seed=22)
    detector = AnomalyDetector().fit([c["waveform"] for c in train],
                                     [c["waveform"] for c in val])
    y_true = np.array([c["label"] for c in test])
    y_pred = detector.predict([c["waveform"] for c in test])
    accuracy = (y_true == y_pred).mean()
    assert accuracy > 0.7  # clearly better than chance on synthetic faults


def test_detector_requires_fit():
    with pytest.raises(RuntimeError):
        AnomalyDetector().predict([np.zeros(SAMPLE_RATE, dtype=np.float32)])


def test_blind_quiz_balanced_and_scoring():
    quiz = make_quiz(10, seed=5)
    assert len(quiz) == 10
    assert sum(c["label"] for c in quiz) == 5
    for clip in quiz:
        clip["guess"] = clip["label"]  # perfect listener
    result = score_quiz(quiz, [0] * 10)
    assert result["human_accuracy"] == 1.0
    assert result["model_accuracy"] == 0.5


def test_periodicity_dim_and_finite():
    import sys
    sys.path.insert(0, "src")
    from periodicity import periodicity_features, PERIODICITY_DIM
    import numpy as np
    t = np.arange(16000) / 16000
    x = np.sin(2 * np.pi * 60 * t) * (1 + 0.5 * np.sin(2 * np.pi * 60 * t))
    f = periodicity_features(x)
    assert f.shape == (PERIODICITY_DIM,) == (14,)
    assert np.all(np.isfinite(f))
