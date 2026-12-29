"""Periodicity / modulation features (v2).

Motivation: v1 frame-averaged MFCC/spectral features missed synthetic
imbalance (47% recall) because a once-per-revolution thump shares the
shaft frequency with normal harmonics and mean/std summarisation
discards *when* energy repeats. These features describe the amplitude
envelope's repetition directly:

- envelope autocorrelation peak in the 20-200 Hz lag range, its lag
  (dominant modulation rate), and harmonic reinforcement at 2x/3x lag
- modulation-spectrum band energies (10-30/30-60/60-120/120-250 Hz),
  peak frequency and peak prominence
- envelope crest factor and coefficient of variation
"""
from __future__ import annotations

import numpy as np
from scipy.signal import hilbert, resample_poly

ENV_SR = 1000  # envelope sample rate after decimation


def _envelope(signal: np.ndarray, sr: int) -> np.ndarray:
    env = np.abs(hilbert(signal))
    if sr != ENV_SR:
        g = np.gcd(sr, ENV_SR)
        env = resample_poly(env, ENV_SR // g, sr // g)
    return env


def periodicity_features(signal: np.ndarray, sr: int = 16_000) -> np.ndarray:
    signal = np.asarray(signal, dtype=np.float64)
    if signal.ndim > 1:
        signal = signal.mean(axis=1)
    signal = signal - signal.mean()
    env = _envelope(signal, sr)
    env_ac = env - env.mean()

    # Normalised autocorrelation via FFT.
    n = len(env_ac)
    spec = np.fft.rfft(env_ac, n=2 * n)
    ac = np.fft.irfft(spec * np.conj(spec))[:n]
    ac = ac / (ac[0] + 1e-12)

    # Lags for 20-200 Hz modulation at ENV_SR.
    lo, hi = ENV_SR // 200, ENV_SR // 20  # 5..50 samples
    window = ac[lo:hi + 1]
    peak_idx = int(np.argmax(window))
    peak_lag = lo + peak_idx
    peak_val = float(window[peak_idx])
    peak_freq = ENV_SR / peak_lag
    harmonics = [float(ac[min(k * peak_lag, n - 1)]) for k in (2, 3)]
    ac_mean = float(window.mean())
    ac_std = float(window.std())

    # Modulation spectrum.
    mod = np.abs(np.fft.rfft(env_ac * np.hanning(n))) ** 2
    freqs = np.fft.rfftfreq(n, d=1 / ENV_SR)
    total = mod[1:].sum() + 1e-12
    bands = []
    for a, b in [(10, 30), (30, 60), (60, 120), (120, 250)]:
        m = (freqs >= a) & (freqs < b)
        bands.append(float(mod[m].sum() / total))
    m = (freqs >= 10) & (freqs < 250)
    mod_peak_freq = float(freqs[m][np.argmax(mod[m])])
    mod_peak_share = float(mod[m].max() / total)

    crest = float(env.max() / (np.sqrt((env ** 2).mean()) + 1e-12))
    cv = float(env.std() / (env.mean() + 1e-12))

    feats = np.array([peak_val, peak_freq, *harmonics, ac_mean, ac_std,
                      *bands, mod_peak_freq, mod_peak_share, crest, cv],
                     dtype=np.float64)
    assert np.all(np.isfinite(feats))
    return feats


PERIODICITY_DIM = len(periodicity_features(np.zeros(16_000)))
