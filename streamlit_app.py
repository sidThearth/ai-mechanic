"""AI Mechanic Streamlit app.

Tabs:
  Detect     - generate or upload a clip, get an anomaly score + verdict
  Blind test - listen to 10 unlabelled clips, guess, then compare with
               the model and ground truth
  Metrics    - held-out test results from reports/metrics.json

Run:  streamlit run streamlit_app.py
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import streamlit as st
from scipy.io import wavfile
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from blind_test import make_quiz, score_quiz          # noqa: E402
from model import AnomalyDetector                     # noqa: E402
from synth import SAMPLE_RATE, generate_clip          # noqa: E402

st.set_page_config(page_title="AI Mechanic", page_icon="🔧", layout="wide")
st.title("🔧 AI Mechanic: machine-sound anomaly detection")
st.caption(
    "Trained only on healthy-machine sounds (IsolationForest over MFCC + "
    "spectral features). Data is synthetic, generated in src/synth.py; "
    "see the README for honest limitations.")


@st.cache_resource
def load_detector() -> AnomalyDetector:
    path = ROOT / "models" / "detector.pkl"
    if path.exists():
        return AnomalyDetector.load(path)
    # Fall back to training on the fly so the app works before train.py.
    from synth import generate_dataset
    train = generate_dataset(240, 0, seed=42)
    val = generate_dataset(80, 0, seed=43)
    return AnomalyDetector().fit([c["waveform"] for c in train],
                                 [c["waveform"] for c in val])


detector = load_detector()


def to_wav_bytes(wave: np.ndarray, sr: int = SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    wavfile.write(buf, sr, (np.clip(wave, -1, 1) * 32767).astype(np.int16))
    return buf.getvalue()


def verdict(wave: np.ndarray) -> tuple[float, bool]:
    score = float(detector.anomaly_scores([wave])[0])
    return score, score > detector.threshold


def show_waveform(wave: np.ndarray) -> None:
    step = max(1, len(wave) // 800)
    st.line_chart(wave[::step], height=160)


tab_detect, tab_blind, tab_metrics = st.tabs(
    ["Detect", "Blind listening test", "Metrics"])

with tab_detect:
    source = st.radio("Clip source",
                      ["Generate a sample", "Upload a WAV file"],
                      horizontal=True)
    wave = None
    if source == "Generate a sample":
        kind = st.selectbox("Sample type",
                            ["Random (label hidden)", "Normal", "Anomalous"])
        if st.button("Generate clip"):
            rng = np.random.default_rng()
            label = {"Normal": 0, "Anomalous": 1}.get(
                kind, int(rng.integers(0, 2)))
            wave, fault = generate_clip(label, rng)
            st.session_state["detect_wave"] = wave
            st.session_state["detect_truth"] = fault
    else:
        uploaded = st.file_uploader("WAV file", type=["wav"])
        if uploaded is not None:
            sr, data = wavfile.read(io.BytesIO(uploaded.read()))
            if data.ndim > 1:
                data = data.mean(axis=1)
            data = data.astype(np.float64)
            if np.abs(data).max() > 1.5:  # integer PCM
                data /= 32768.0
            if sr != SAMPLE_RATE:
                from math import gcd
                g = gcd(sr, SAMPLE_RATE)
                data = resample_poly(data, SAMPLE_RATE // g, sr // g)
            st.session_state["detect_wave"] = data.astype(np.float32)
            st.session_state["detect_truth"] = None

    wave = st.session_state.get("detect_wave")
    if wave is not None:
        st.audio(to_wav_bytes(wave), format="audio/wav")
        show_waveform(wave)
        score, is_anomaly = verdict(wave)
        col1, col2, col3 = st.columns(3)
        col1.metric("Anomaly score", f"{score:.3f}")
        col2.metric("Threshold", f"{detector.threshold:.3f}")
        col3.metric("Verdict", "⚠️ ANOMALY" if is_anomaly else "✅ Normal")
        truth = st.session_state.get("detect_truth")
        if truth:
            with st.expander("Reveal ground truth"):
                st.write(f"This clip was generated as: **{truth}**")

with tab_blind:
    st.write("Listen to each clip and guess. Labels stay hidden until "
             "you submit. Can you beat the model?")
    if st.button("Start a new blind test (10 clips)"):
        st.session_state["quiz"] = make_quiz(10)
        st.session_state["quiz_submitted"] = False
    quiz = st.session_state.get("quiz")
    if quiz:
        for i, clip in enumerate(quiz):
            st.markdown(f"**Clip {i + 1}**")
            st.audio(to_wav_bytes(clip["waveform"]), format="audio/wav")
            choice = st.radio(
                f"Your guess for clip {i + 1}",
                ["Normal", "Anomaly"], index=None, horizontal=True,
                key=f"guess_{i}", label_visibility="collapsed")
            clip["guess"] = None if choice is None else int(choice == "Anomaly")
        if st.button("Submit guesses"):
            st.session_state["quiz_submitted"] = True
        if st.session_state.get("quiz_submitted"):
            model_preds = detector.predict([c["waveform"] for c in quiz])
            result = score_quiz(quiz, list(model_preds))
            if result["answered"] == 0:
                st.warning("Answer at least one clip first.")
            else:
                col1, col2 = st.columns(2)
                col1.metric("You", f"{result['human_correct']}/"
                            f"{result['answered']} "
                            f"({result['human_accuracy']:.0%})")
                col2.metric("Model", f"{result['model_correct']}/"
                            f"{result['answered']} "
                            f"({result['model_accuracy']:.0%})")
                rows = [{
                    "clip": i + 1,
                    "truth": c["fault"],
                    "your guess": {0: "normal", 1: "anomaly",
                                   None: "-"}[c["guess"]],
                    "model": "anomaly" if p else "normal",
                } for i, (c, p) in enumerate(zip(quiz, model_preds))]
                st.dataframe(rows, width="stretch")

with tab_metrics:
    metrics_path = ROOT / "reports" / "metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text())
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("ROC AUC", f"{metrics['roc_auc']:.3f}")
        col2.metric("Accuracy", f"{metrics['accuracy']:.1%}")
        col3.metric("Recall (faults caught)", f"{metrics['recall']:.1%}")
        col4.metric("False alarms", f"{metrics['false_alarm_rate_on_test_normals']:.1%}")
        st.write("Per-fault recall:")
        st.dataframe(
            [{"fault": k, "clips": v["n"], "recall": f"{v['recall']:.0%}"}
             for k, v in metrics["per_fault_recall"].items()],
            width="stretch")
        st.caption("Held-out synthetic test set. These numbers describe "
                   "this synthetic benchmark only, not real machines.")
    else:
        st.info("Run `python src/train.py` to generate metrics.")
