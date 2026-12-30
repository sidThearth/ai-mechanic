import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from features import extract_features          # noqa: E402
from logmel import (CONTEXT_DIM, N_MEL, POOLED_DIM, context_embeddings,  # noqa: E402
                    logmel_frames, pooled_embedding)
from stats import (auc_bootstrap_ci, bootstrap_mean_ci,  # noqa: E402
                   holm_correction, paired_comparison)
from train_v3 import gain_transform            # noqa: E402


def _signal(seconds=2.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(16_000 * seconds)) / 16_000
    return (0.1 * np.sin(2 * np.pi * 120 * t)
            + 0.03 * np.sin(2 * np.pi * 900 * t)
            + 0.01 * rng.standard_normal(len(t)))


def test_logmel_frame_shape_and_finite():
    frames = logmel_frames(_signal(10.0))
    assert frames.shape == (311, N_MEL)  # 10 s MIMII clip geometry
    assert np.all(np.isfinite(frames))


def test_pooled_and_context_dims():
    frames = logmel_frames(_signal())
    assert pooled_embedding(frames).shape == (POOLED_DIM,)
    ctx = context_embeddings(frames)
    assert ctx.shape == (len(frames), CONTEXT_DIM)
    # Centre frame of each context row is the frame itself.
    centre = ctx[:, 2 * N_MEL:3 * N_MEL]
    np.testing.assert_allclose(centre, frames, rtol=1e-6)


def test_gain_transform_matches_waveform_scaling():
    x = _signal()
    g_db = np.array([6.0])
    g = 10 ** (6.0 / 20.0)

    pool = np.concatenate([pooled_embedding(logmel_frames(x)),
                           np.abs(np.diff(logmel_frames(x), axis=0)
                                  ).mean(axis=0)])[None, :192]
    pool_scaled = pooled_embedding(logmel_frames(x * g))[None, :]
    np.testing.assert_allclose(
        gain_transform("logmel_pool", pool, g_db), pool_scaled, atol=1e-4)

    v1 = extract_features(x)[None, :83]
    v1_scaled = extract_features(x * g)[None, :83]
    np.testing.assert_allclose(
        gain_transform("v1", v1, g_db), v1_scaled, atol=1e-6)

    rms = v1[:, 74:77]
    np.testing.assert_allclose(
        gain_transform("rms", rms, g_db), v1_scaled[:, 74:77], atol=1e-9)


def test_bootstrap_mean_ci_contains_mean():
    out = bootstrap_mean_ci(np.array([0.6, 0.7, 0.8, 0.9]), n_boot=2000)
    assert out["ci95"][0] <= out["mean"] <= out["ci95"][1]
    assert out["n"] == 4


def test_paired_comparison_detects_consistent_win():
    a = np.array([0.9, 0.85, 0.88, 0.92, 0.87, 0.9])
    b = a - 0.1
    out = paired_comparison(a, b, n_boot=2000)
    assert out["wins"] == 6 and out["losses"] == 0
    assert out["mean_diff"] > 0.09
    assert out["wilcoxon_p"] < 0.05


def test_holm_correction_is_monotone_and_bounded():
    adj = holm_correction({"a": 0.01, "b": 0.04, "c": 0.5})
    assert adj["a"] <= adj["b"] <= adj["c"] <= 1.0
    assert adj["a"] >= 0.01


def test_auc_bootstrap_ci_perfect_separation():
    y = np.array([0] * 20 + [1] * 20)
    s = np.concatenate([np.linspace(0, 0.4, 20), np.linspace(0.6, 1, 20)])
    out = auc_bootstrap_ci(y, s, n_boot=200)
    assert out["roc_auc"] == 1.0
    assert out["ci95"][1] <= 1.0
