import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from logmel import (gain_augment_pooled, logmel_frames,  # noqa: E402
                    pooled_delta_embedding, shift_pooled_gain)


def _signal(seconds=2.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(16_000 * seconds)) / 16_000
    return (0.1 * np.sin(2 * np.pi * 120 * t)
            + 0.03 * np.sin(2 * np.pi * 900 * t)
            + 0.01 * rng.standard_normal(len(t)))


def test_shift_matches_scaled_waveform():
    x = _signal()
    base = pooled_delta_embedding(logmel_frames(x))[None, :]
    for g_db in (-12.0, -6.0, 3.0, 6.0):
        scaled = pooled_delta_embedding(
            logmel_frames(x * (10 ** (g_db / 20.0))))
        np.testing.assert_allclose(
            shift_pooled_gain(base, g_db)[0], scaled, atol=1e-4)


def test_shift_leaves_std_delta_invariant_and_zero_is_identity():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((5, 256))
    np.testing.assert_allclose(shift_pooled_gain(X, 0.0), X)
    shifted = shift_pooled_gain(X, np.array([-6.0, -3, 0, 3, 6]))
    np.testing.assert_allclose(shifted[:, 64:128], X[:, 64:128])
    np.testing.assert_allclose(shifted[:, 192:], X[:, 192:])
    # Mean and p95 blocks move by the same per-row constant.
    np.testing.assert_allclose(shifted[:, :64] - X[:, :64],
                               shifted[:, 128:192] - X[:, 128:192])


def test_augment_replicates_per_gain_64_and_128():
    rng = np.random.default_rng(2)
    X64 = rng.standard_normal((4, 256))
    aug = gain_augment_pooled(X64, [-6, 0, 6], n_mel=64)
    assert aug.shape == (12, 256)
    np.testing.assert_allclose(aug[4:8], X64)  # 0 dB block is identity
    X128 = rng.standard_normal((4, 512))
    aug128 = gain_augment_pooled(X128, [-6, 6], n_mel=128)
    assert aug128.shape == (8, 512)
    np.testing.assert_allclose(aug128[:, 128:256], np.vstack([X128, X128])[:, 128:256])
