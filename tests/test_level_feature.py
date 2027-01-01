import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from logmel import (gain_normalised_frames, gn_plus_level,  # noqa: E402
                    level_scalar_from_pooled, logmel_frames,
                    pooled_delta_embedding, shift_level_gain)


def _signal(seconds=2.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(16_000 * seconds)) / 16_000
    return (0.1 * np.sin(2 * np.pi * 120 * t)
            + 0.03 * np.sin(2 * np.pi * 900 * t)
            + 0.01 * rng.standard_normal(len(t)))


def test_level_is_grand_mean_and_reconstructs_raw_mean_block():
    frames = logmel_frames(_signal())
    raw = pooled_delta_embedding(frames)[None, :]
    gn = pooled_delta_embedding(gain_normalised_frames(frames))[None, :]
    level = level_scalar_from_pooled(raw)
    assert abs(level[0, 0] - frames.mean()) < 1e-5
    # raw mean block = gn mean block + level, exactly.
    np.testing.assert_allclose(raw[:, :64], gn[:, :64] + level,
                               atol=1e-5)
    # std/delta blocks are already level-free.
    np.testing.assert_allclose(raw[:, 64:128], gn[:, 64:128],
                               atol=1e-5)
    np.testing.assert_allclose(raw[:, 192:], gn[:, 192:], atol=1e-5)


def test_gn_plus_level_shape_and_gain_shift_matches_waveform():
    x = _signal()
    base = gn_plus_level(
        pooled_delta_embedding(
            gain_normalised_frames(logmel_frames(x)))[None, :],
        pooled_delta_embedding(logmel_frames(x))[None, :])
    assert base.shape == (1, 257)
    for g_db in (-12.0, -6.0, 3.0, 6.0, 12.0):
        scaled_frames = logmel_frames(x * (10 ** (g_db / 20.0)))
        scaled = gn_plus_level(
            pooled_delta_embedding(
                gain_normalised_frames(scaled_frames))[None, :],
            pooled_delta_embedding(scaled_frames)[None, :])
        np.testing.assert_allclose(
            shift_level_gain(base, g_db), scaled, atol=1e-4)


def test_shift_level_gain_per_row_and_zero_identity():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((5, 257))
    np.testing.assert_allclose(shift_level_gain(X, 0.0), X)
    shifted = shift_level_gain(X, np.array([-6.0, -3, 0, 3, 6]))
    np.testing.assert_allclose(shifted[:, :-1], X[:, :-1])
    expected = 2 * np.log(10 ** (np.array([-6.0, -3, 0, 3, 6]) / 20))
    np.testing.assert_allclose(shifted[:, -1] - X[:, -1], expected)
