"""Compact dashboard payload from reports/metrics_v4.json.

Same handoff pattern as v3: the AI Mechanic Paper Dashboard space is
edited through the artifact tools by the main agent; this file is the
checked data handoff, generated from the metrics file so numbers
cannot drift by transcription.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    m = json.loads((ROOT / "reports" / "metrics_v4.json").read_text())
    models = [{
        "name": name,
        "mean_auc_full_train": round(v["mean_auc"], 4),
        "ci95_over_machine_ids": [round(x, 4) for x in
                                  v["mean_auc_ci95_over_machine_ids"]],
        "full_test_mean_auc": round(v["full_test_mean_auc"], 4),
        "mean_auc_150_train": round(
            m["models_150_train"][name]["mean_auc"], 4),
        "per_machine_mean_auc": {k: round(x, 4) for k, x in
                                 v["per_machine_mean_auc"].items()},
        "pooled_recall": round(
            v["pooled_threshold_metrics"]["recall"], 4),
        "pooled_false_alarm_rate": round(
            v["pooled_threshold_metrics"]["false_alarm_rate"], 4),
    } for name, v in m["models_full_train"].items()]
    payload = {
        "experiment": "Paper v4: gain-normalised log-mel pooling + "
                      "full training set (all MIMII dev clips)",
        "dataset": m["dataset"],
        "protocol": m["protocol"],
        "models": models,
        "learning_curve_oneclass_svm": m["learning_curve_oneclass_svm"],
        "gain_robustness_mean_auc_analytic":
            m["gain_robustness_mean_auc_analytic"],
        "gain_robustness_mean_auc_empirical_waveform":
            m["gain_robustness_mean_auc_empirical_waveform"],
        "significance_vs_logmel_pool_delta_full_train": {
            name: {k: c[k] for k in
                   ("mean_diff", "ci95", "wins", "losses",
                    "wilcoxon_p", "wilcoxon_p_holm", "sign_test_p")}
            for name, c in m["significance"]
            ["comparisons_vs_baseline"].items()},
        "honest_angle": "Synthetic AUC 0.946 collapses on real MIMII; "
                        "absolute-level (RMS) features are a brittle "
                        "shortcut under gain change. V4 tests whether "
                        "gain-normalised log-mel keeps the spectral "
                        "signal without the level shortcut, at full "
                        "training scale. No SOTA or acceptance claim; "
                        "DCASE Task 2 is established.",
        "notes": m["notes"],
    }
    out = ROOT / "reports" / "dashboard_v4.json"
    out.write_text(json.dumps(payload, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
