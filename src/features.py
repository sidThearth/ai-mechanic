"""Hand-rolled MFCC + spectral features (NumPy/SciPy only, no librosa).

MFCC pipeline: pre-emphasis -> framing -> Hamming window -> FFT power
spectrum -> 26-band mel filterbank -> log -> DCT-II, keeping 13 coeffs.
Each frame-level quantity is summarised over time with mean and std, and
combined with spectral descriptors (centroid, bandwidth, rolloff,
flatness, entropy, band-energy ratios, zero-crossing rate, RMS dynamics).
"""
from __future__ import annotations

import numpy as np
from scipy.fft import dct, rfft

FRAME_LEN = 400        # 25 ms at 16 kHz
HOP = 160              # 10 ms
N_MEL = 26
N_MFCC = 13
BANDS = [(0, 250), (250, 500), (500, 1000), (1000, 2000),
         (2000, 4000), (4000, 8000)]


def _frames(signal: np.ndarray) -> np.ndarray:
    if len(signal) < FRAME_LEN:
        signal = np.pad(signal, (0, FRAME_LEN - len(signal)))
    n_frames = 1 + (len(signal) - FRAME_LEN) // HOP
    idx = np.arange(FRAME_LEN)[None, :] + HOP * np.arange(n_frames)[:, None]
    return signal[idx]


def _mel_filterbank(sr: int, n_fft: int, n_mel: int = N_MEL) -> np.ndarray:
    low_mel = 2595 * np.log10(1 + 0 / 700)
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


def mfcc(signal: np.ndarray, sr: int = 16_000) -> np.ndarray:
    """Return MFCC matrix of shape (n_frames, N_MFCC)."""
    emphasised = np.append(signal[0], signal[1:] - 0.97 * signal[:-1])
    frames = _frames(emphasised) * np.hamming(FRAME_LEN)
    power = (np.abs(rfft(frames, n=512, axis=1)) ** 2) / 512
    fb = _mel_filterbank(sr, 512)
    mel_energy = np.maximum(power @ fb.T, 1e-12)
    coeffs = dct(np.log(mel_energy), type=2, axis=1, norm="ortho")
    return coeffs[:, :N_MFCC]


def _spectral(signal: np.ndarray, sr: int) -> dict[str, np.ndarray]:
    frames = _frames(signal) * np.hamming(FRAME_LEN)
    mag = np.abs(rfft(frames, n=512, axis=1)) + 1e-12
    power = mag**2
    freqs = np.fft.rfftfreq(512, d=1 / sr)
    total = power.sum(axis=1, keepdims=True)
    norm_power = power / total

    centroid = (norm_power * freqs).sum(axis=1)
    bandwidth = np.sqrt((norm_power * (freqs - centroid[:, None]) ** 2).sum(axis=1))
    cumulative = np.cumsum(norm_power, axis=1)
    rolloff = freqs[np.argmax(cumulative >= 0.85, axis=1)]
    flatness = np.exp(np.log(mag).mean(axis=1)) / mag.mean(axis=1)
    entropy = -(norm_power * np.log(norm_power + 1e-12)).sum(axis=1)

    out = {
        "centroid": centroid, "bandwidth": bandwidth, "rolloff": rolloff,
        "flatness": flatness, "entropy": entropy,
    }
    for low, high in BANDS:
        mask = (freqs >= low) & (freqs < high)
        out[f"band_{low}_{high}"] = norm_power[:, mask].sum(axis=1)
    return out


def extract_features(signal: np.ndarray, sr: int = 16_000) -> np.ndarray:
    """Fixed-length feature vector for one clip."""
    signal = np.asarray(signal, dtype=np.float64)
    if signal.ndim > 1:  # downmix to mono
        signal = signal.mean(axis=1)
    signal = signal - signal.mean()

    coeffs = mfcc(signal, sr)
    parts = [coeffs.mean(axis=0), coeffs.std(axis=0)]
    # Delta MFCC dynamics (how fast the timbre changes).
    delta = np.diff(coeffs, axis=0)
    parts += [np.abs(delta).mean(axis=0), delta.std(axis=0)]

    spectral = _spectral(signal, sr)
    for values in spectral.values():
        parts.append(np.array([values.mean(), values.std()]))

    frames = _frames(signal)
    rms = np.sqrt((frames**2).mean(axis=1) + 1e-12)
    zcr = (np.abs(np.diff(np.sign(frames), axis=1)) > 0).mean(axis=1)
    crest = np.abs(frames).max(axis=1) / rms
    for values in (rms, zcr, crest):
        parts.append(np.array([values.mean(), values.std(),
                               np.percentile(values, 95)]))
    features = np.concatenate(parts)
    assert np.all(np.isfinite(features)), "non-finite feature produced"
    return features


FEATURE_DIM = len(extract_features(np.zeros(16_000)))
