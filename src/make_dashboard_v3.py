"""Compact dashboard payload from reports/metrics_v3.json.

The AI Mechanic Paper Dashboard space is edited through the artifact
tools by the main agent; this file is the checked data handoff for
that update (experiments, failures, next steps), generated from the
metrics file so numbers cannot drift by transcription.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    m = json.loads((ROOT / "reports" / "metrics_v3.json").read_text())
    models = [{
        "name": name,
        "mean_auc": round(v["mean_auc"], 4),
        "ci95_over_machine_ids": [round(x, 4) for x in
                                  v["mean_auc_ci95_over_machine_ids"]],
        "per_machine_mean_auc": {k: round(x, 4) for k, x in
                                 v["per_machine_mean_auc"].items()},
        "pooled_recall": round(
            v["pooled_threshold_metrics"]["recall"], 4),
        "pooled_false_alarm_rate": round(
            v["pooled_threshold_metrics"]["false_alarm_rate"], 4),
    } for name, v in m["models"].items()]
    payload = {
        "experiment": "Paper v3: log-mel frame/pooled vs clip features, "
                      "all MIMII types/ids, gain robustness, stats",
        "dataset": m["dataset"],
        "protocol": m["protocol"],
        "models": models,
        "learning_curve_oneclass_svm": m["learning_curve_oneclass_svm"],
        "gain_robustness_mean_auc": m["gain_robustness_mean_auc"],
        "significance_vs_v1_oneclass_svm": {
            name: {k: c[k] for k in
                   ("mean_diff", "ci95", "wins", "losses",
                    "wilcoxon_p", "wilcoxon_p_holm", "sign_test_p")}
            for name, c in m["significance"]
            ["comparisons_vs_baseline"].items()},
        "honest_angle": "Synthetic AUC 0.946 collapses on real MIMII; "
                        "frame-level log-mel does not automatically "
                        "fix it at this training scale, and absolute-"
                        "level (RMS) features are a brittle shortcut "
                        "under gain change. No SOTA or acceptance "
                        "claim; DCASE Task 2 is established.",
        "notes": m["notes"],
    }
    out = ROOT / "reports" / "dashboard_v3.json"
    out.write_text(json.dumps(payload, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
