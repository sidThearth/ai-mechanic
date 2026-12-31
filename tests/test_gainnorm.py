import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from logmel import (gain_normalised_frames, logmel_frames,  # noqa: E402
                    pooled_delta_embedding)


def _signal(seconds=2.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(16_000 * seconds)) / 16_000
    return (0.1 * np.sin(2 * np.pi * 120 * t)
            + 0.03 * np.sin(2 * np.pi * 900 * t)
            + 0.01 * rng.standard_normal(len(t)))


def test_gain_normalised_is_gain_invariant():
    x = _signal()
    for mode in ("clip", "frame"):
        base = pooled_delta_embedding(
            gain_normalised_frames(logmel_frames(x), mode))
        for g_db in (-6.0, -3.0, 3.0, 6.0):
            g = 10 ** (g_db / 20.0)
            scaled = pooled_delta_embedding(
                gain_normalised_frames(logmel_frames(x * g), mode))
            np.testing.assert_allclose(scaled, base, atol=1e-4)


def test_gain_normalised_removes_level_only():
    frames = logmel_frames(_signal())
    clip = gain_normalised_frames(frames, "clip")
    assert abs(float(clip.mean())) < 1e-5
    # Band shape and dynamics survive: std/delta blocks unchanged.
    raw = pooled_delta_embedding(frames)
    gn = pooled_delta_embedding(clip)
    np.testing.assert_allclose(gn[64:128], raw[64:128], atol=1e-5)
    np.testing.assert_allclose(gn[192:], raw[192:], atol=1e-5)
    frame = gain_normalised_frames(frames, "frame")
    np.testing.assert_allclose(frame.mean(axis=1), 0.0, atol=1e-5)


def test_pooled_delta_dims_64_and_128():
    x = _signal()
    assert pooled_delta_embedding(logmel_frames(x, n_mel=64)).shape == (256,)
    assert pooled_delta_embedding(
        logmel_frames(x, n_mel=128)).shape == (512,)
