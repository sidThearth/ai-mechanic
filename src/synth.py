"""Synthetic industrial-machine sound generation.

No external dataset is downloaded. Normal clips model a rotating machine:
a harmonic stack at a shaft frequency plus amplitude modulation and
band-limited noise. Anomalous clips add one fault signature on top of the
same base, with randomised strength so that some faults are subtle:

- ``bearing_whine`` : a high-frequency tonal component that drifts
- ``imbalance``     : a strong once-per-revolution low-frequency thump
- ``looseness``     : irregular short clicks / rattles
- ``cavitation``    : bursts of broadband noise

Every clip is RMS-normalised to a randomised target level, so loudness
alone does not separate the classes.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt

SAMPLE_RATE = 16_000
DURATION_S = 1.5
FAULT_TYPES = ("bearing_whine", "imbalance", "looseness", "cavitation")


def _band_noise(rng: np.random.Generator, n: int, sr: int,
                low: float, high: float) -> np.ndarray:
    noise = rng.standard_normal(n)
    sos = butter(4, [low, high], btype="bandpass", fs=sr, output="sos")
    out = sosfilt(sos, noise)
    return out / (np.std(out) + 1e-12)


def _base_machine(rng: np.random.Generator, n: int, sr: int) -> np.ndarray:
    t = np.arange(n) / sr
    shaft_hz = rng.uniform(45, 75)          # ~2700-4500 rpm
    drift = rng.uniform(-0.01, 0.01)        # slow speed drift
    phase = 2 * np.pi * shaft_hz * (t + drift * t**2)
    signal = np.zeros(n)
    n_harmonics = int(rng.integers(4, 8))
    for k in range(1, n_harmonics + 1):
        amp = rng.uniform(0.5, 1.0) / k**rng.uniform(0.8, 1.4)
        signal += amp * np.sin(k * phase + rng.uniform(0, 2 * np.pi))
    # Amplitude modulation from rotation / load variation.
    am_rate = shaft_hz / rng.uniform(1.5, 3.0)
    signal *= 1.0 + rng.uniform(0.05, 0.25) * np.sin(2 * np.pi * am_rate * t)
    # Room / airflow noise, mostly low-mid band.
    signal += rng.uniform(0.15, 0.45) * _band_noise(rng, n, sr, 80, 2500)
    # Occasional faint mains hum, present in both classes.
    if rng.random() < 0.5:
        signal += rng.uniform(0.02, 0.08) * np.sin(2 * np.pi * 100 * t)
    return signal


def _add_fault(signal: np.ndarray, fault: str,
               rng: np.random.Generator, sr: int) -> np.ndarray:
    n = len(signal)
    t = np.arange(n) / sr
    strength = rng.uniform(0.25, 1.0)  # some faults are deliberately subtle
    if fault == "bearing_whine":
        f0 = rng.uniform(2200, 4200)
        f1 = f0 * rng.uniform(0.92, 1.08)
        freq = np.linspace(f0, f1, n)
        phase = 2 * np.pi * np.cumsum(freq) / sr
        envelope = 0.6 + 0.4 * np.sin(2 * np.pi * rng.uniform(3, 9) * t)
        signal = signal + strength * rng.uniform(0.25, 0.6) * envelope * np.sin(phase)
    elif fault == "imbalance":
        rate = rng.uniform(45, 75)
        thump = np.sin(2 * np.pi * rate * t) ** 3
        signal = signal + strength * rng.uniform(0.8, 1.6) * thump
        signal = signal + strength * 0.4 * np.sin(4 * np.pi * rate * t)
    elif fault == "looseness":
        clicks = np.zeros(n)
        n_clicks = int(rng.integers(6, 26))
        positions = rng.integers(0, n - 200, size=n_clicks)
        decay = np.exp(-np.arange(200) / rng.uniform(15, 45))
        burst = _band_noise(rng, 200, sr, 800, 6000) * decay
        for pos in positions:
            clicks[pos:pos + 200] += rng.uniform(0.4, 1.2) * burst
        signal = signal + strength * rng.uniform(0.5, 1.1) * clicks
    elif fault == "cavitation":
        noise = _band_noise(rng, n, sr, 1500, 7500)
        gate = (np.sin(2 * np.pi * rng.uniform(2, 6) * t + rng.uniform(0, 6))
                > rng.uniform(-0.2, 0.5)).astype(float)
        # Smooth the gate so bursts have soft edges.
        kernel = np.ones(400) / 400
        gate = np.convolve(gate, kernel, mode="same")
        signal = signal + strength * rng.uniform(0.35, 0.8) * gate * noise
    else:
        raise ValueError(f"unknown fault type: {fault}")
    return signal


def generate_clip(label: int, rng: np.random.Generator,
                  sr: int = SAMPLE_RATE,
                  duration_s: float = DURATION_S) -> tuple[np.ndarray, str]:
    """Return (float32 waveform in [-1, 1], fault_type or 'normal')."""
    n = int(sr * duration_s)
    signal = _base_machine(rng, n, sr)
    fault = "normal"
    if label == 1:
        fault = str(rng.choice(FAULT_TYPES))
        signal = _add_fault(signal, fault, rng, sr)
    # Randomised RMS target: loudness must not be the giveaway.
    target_rms = rng.uniform(0.12, 0.3)
    signal = signal / (np.sqrt(np.mean(signal**2)) + 1e-12) * target_rms
    signal = np.clip(signal, -0.98, 0.98)
    return signal.astype(np.float32), fault


def generate_dataset(n_normal: int, n_anomaly: int, seed: int,
                     sr: int = SAMPLE_RATE) -> list[dict]:
    """Generate a labelled list of clips: dicts with waveform/label/fault."""
    rng = np.random.default_rng(seed)
    clips = []
    for _ in range(n_normal):
        wave, fault = generate_clip(0, rng, sr)
        clips.append({"waveform": wave, "label": 0, "fault": fault})
    for _ in range(n_anomaly):
        wave, fault = generate_clip(1, rng, sr)
        clips.append({"waveform": wave, "label": 1, "fault": fault})
    rng.shuffle(clips)
    return clips
