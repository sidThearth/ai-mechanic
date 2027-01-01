"""Frame-level log-mel features (NumPy/SciPy only, no librosa).

Paper v3: the v1/v2 clip-level hand-crafted features collapsed on real
MIMII audio (synthetic AUC 0.946 -> real mean AUC 0.689 IsolationForest,
0.795 OneClassSVM). This module provides the standard DCASE-style
representation those features lacked: a log-mel spectrogram kept at
frame level, so models can score short time windows instead of one
mean/std summary per 10 s clip.

Defaults follow the DCASE 2020 Task 2 baseline geometry (1024-sample
frames, 512 hop at 16 kHz, 5-frame context) but with 64 mel bands
instead of 128, keeping the lightweight-CPU angle of the project.
"""
from __future__ import annotations

import numpy as np
from scipy.fft import rfft

FRAME_LEN = 1024       # 64 ms at 16 kHz
HOP = 512              # 32 ms
N_MEL = 64
FMIN = 50.0
CONTEXT = 5            # frames concatenated per embedding (t-2 .. t+2)


def _mel_filterbank(sr: int, n_fft: int, n_mel: int = N_MEL,
                    fmin: float = FMIN) -> np.ndarray:
    low_mel = 2595 * np.log10(1 + fmin / 700)
    high_mel = 2595 * np.log10(1 + (sr / 2) / 700)
    mel_points = np.linspace(low_mel, high_mel, n_mel + 2)
    hz_points = 700 * (10 ** (mel_points / 2595) - 1)
    bins = np.floor((n_fft + 1) * hz_points / sr).astype(int)
    fb = np.zeros((n_mel, n_fft // 2 + 1))
    for m in range(1, n_mel + 1):
        left, centre, right = bins[m - 1], bins[m], bins[m + 1]
        for k in range(left, centre):
            if centre > left:
                fb[m - 1, k] = (k - left) / (centre - left)
        for k in range(centre, right):
            if right > centre:
                fb[m - 1, k] = (right - k) / (right - centre)
    return fb


_FB_CACHE: dict[tuple, np.ndarray] = {}


def logmel_frames(signal: np.ndarray, sr: int = 16_000,
                  n_mel: int = N_MEL) -> np.ndarray:
    """Log-mel spectrogram, shape (n_frames, n_mel), float32.

    A 10 s MIMII clip yields 311 frames. No per-clip normalisation:
    level differences stay in the representation and each per-machine
    model standardises using its own normal training clips.
    """
    signal = np.asarray(signal, dtype=np.float64)
    if signal.ndim > 1:
        signal = signal.mean(axis=1)
    signal = signal - signal.mean()
    if len(signal) < FRAME_LEN:
        signal = np.pad(signal, (0, FRAME_LEN - len(signal)))
    n_frames = 1 + (len(signal) - FRAME_LEN) // HOP
    idx = (np.arange(FRAME_LEN)[None, :]
           + HOP * np.arange(n_frames)[:, None])
    frames = signal[idx] * np.hanning(FRAME_LEN)
    power = (np.abs(rfft(frames, n=FRAME_LEN, axis=1)) ** 2) / FRAME_LEN
    key = (sr, n_mel)
    if key not in _FB_CACHE:
        _FB_CACHE[key] = _mel_filterbank(sr, FRAME_LEN, n_mel)
    mel_energy = power @ _FB_CACHE[key].T
    return np.log(np.maximum(mel_energy, 1e-12)).astype(np.float32)


def pooled_embedding(frames: np.ndarray) -> np.ndarray:
    """Clip-level summary of log-mel frames: mean/std/p95 per band."""
    return np.concatenate([frames.mean(axis=0), frames.std(axis=0),
                           np.percentile(frames, 95, axis=0)]).astype(
                               np.float32)


def pooled_delta_embedding(frames: np.ndarray) -> np.ndarray:
    """Pooled embedding plus mean |frame delta| per band (4 * n_mel)."""
    return np.concatenate(
        [pooled_embedding(frames),
         np.abs(np.diff(frames, axis=0)).mean(axis=0)]).astype(np.float32)


def gain_normalised_frames(frames: np.ndarray,
                           mode: str = "clip") -> np.ndarray:
    """Remove absolute level from log-mel frames (paper v4).

    Scaling a waveform by gain g adds the constant 2*ln(g) to every
    log-mel entry (power spectrogram), so subtracting a level
    statistic makes the representation exactly gain-invariant, up to
    the 1e-12 energy floor in logmel_frames.

    mode="clip": subtract the per-clip grand mean (one scalar). Keeps
        relative level dynamics over time and across bands; removes
        only overall loudness.
    mode="frame": subtract each frame's mean across bands. Keeps only
        spectral shape per frame; also removes frame-to-frame level
        dynamics, which may carry genuine fault energy.
    """
    frames = np.asarray(frames, dtype=np.float64)
    if mode == "clip":
        return (frames - frames.mean()).astype(np.float32)
    if mode == "frame":
        return (frames - frames.mean(axis=1, keepdims=True)).astype(
            np.float32)
    raise ValueError(mode)


def shift_pooled_gain(X: np.ndarray, gains_db, n_mel: int = N_MEL
                      ) -> np.ndarray:
    """Exact pooled-embedding transform for a per-clip gain change.

    Pooled layout is mean/std/p95/delta blocks of n_mel each. Scaling
    a waveform by g adds 2*ln(g) to every log-mel entry, so the mean
    and p95 blocks shift by that constant while std and delta blocks
    are invariant (up to the 1e-12 energy floor in logmel_frames).
    gains_db is a scalar or one value per row of X.
    """
    X = np.asarray(X, dtype=np.float64).copy()
    gains = np.atleast_1d(np.asarray(gains_db, dtype=np.float64))
    if gains.size == 1:
        gains = np.full(len(X), gains[0])
    shift = 2 * np.log(10 ** (gains / 20.0))
    X[:, :n_mel] += shift[:, None]
    X[:, 2 * n_mel:3 * n_mel] += shift[:, None]
    return X


def gain_augment_pooled(X: np.ndarray, gains_db,
                        n_mel: int = N_MEL) -> np.ndarray:
    """Replicate pooled embeddings at each gain in gains_db (v5).

    Training-time gain augmentation without touching waveforms: each
    training clip appears once per listed gain, teaching the detector
    a tolerance band around the recorded level instead of deleting
    level entirely (gain_normalised_frames) or trusting it exactly
    (raw pooled embedding).
    """
    return np.vstack([shift_pooled_gain(X, g, n_mel) for g in gains_db])


def context_embeddings(frames: np.ndarray,
                       context: int = CONTEXT) -> np.ndarray:
    """Stack `context` consecutive frames per row (edge-padded).

    Shape (n_frames, context * n_mel). This is the frame-level
    embedding the DCASE baseline autoencoder consumes.
    """
    if context % 2 == 0:
        raise ValueError("context must be odd")
    pad = context // 2
    padded = np.pad(frames, ((pad, pad), (0, 0)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, context, axis=0)          # (n_frames, n_mel, context)
    # Frame-major order: [t-2 bands, t-1 bands, ..., t+2 bands].
    return windows.transpose(0, 2, 1).reshape(len(frames), -1).astype(
        np.float32)


POOLED_DIM = 3 * N_MEL
CONTEXT_DIM = CONTEXT * N_MEL


def level_scalar_from_pooled(X: np.ndarray, n_mel: int = N_MEL
                             ) -> np.ndarray:
    """Per-clip level scalar from a raw pooled embedding (v6).

    The level removed by gain_normalised_frames(mode="clip") is the
    grand mean of the log-mel frames, which equals the mean of the
    pooled mean-block. Returning it as one explicit scalar lets a
    detector use calibrated level with a controlled weight instead
    of implicitly through all 2*n_mel mean/p95 dimensions (raw) or
    not at all (gn). A waveform gain of g dB shifts this scalar by
    2*ln(10**(g/20)) and leaves the gn embedding unchanged.
    """
    X = np.asarray(X, dtype=np.float64)
    return X[:, :n_mel].mean(axis=1, keepdims=True)


def gn_plus_level(gn_X: np.ndarray, raw_X: np.ndarray,
                  n_mel: int = N_MEL) -> np.ndarray:
    """gn pooled embedding with the level scalar appended (v6)."""
    return np.hstack([np.asarray(gn_X, dtype=np.float64),
                      level_scalar_from_pooled(raw_X, n_mel)])


def shift_level_gain(X: np.ndarray, gains_db) -> np.ndarray:
    """Exact gain transform for gn+level / level-only matrices.

    Only the last column (the level scalar) moves, by
    2*ln(10**(g/20)) per row; every gn column is invariant.
    """
    X = np.asarray(X, dtype=np.float64).copy()
    gains = np.atleast_1d(np.asarray(gains_db, dtype=np.float64))
    if gains.size == 1:
        gains = np.full(len(X), gains[0])
    X[:, -1] += 2 * np.log(10 ** (gains / 20.0))
    return X
