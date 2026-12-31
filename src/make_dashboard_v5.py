"""Compact dashboard payload from reports/metrics_v5.json.

Same handoff pattern as v3/v4: the AI Mechanic Paper Dashboard
space is edited through the artifact tools by the main agent; this
file is the checked data handoff, generated from the metrics file
so numbers cannot drift by transcription.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    m = json.loads((ROOT / "reports" / "metrics_v5.json").read_text())
    models = [{
        "name": name,
        "augmentation_gains_db": v["augmentation_gains_db"],
        "mean_auc_0db": round(v["mean_auc"], 4),
        "ci95_over_machine_ids": [round(x, 4) for x in
                                  v["mean_auc_ci95_over_machine_ids"]],
        "full_test_mean_auc": round(v["full_test_mean_auc"], 4),
        "per_machine_mean_auc": {k: round(x, 4) for k, x in
                                 v["per_machine_mean_auc"].items()},
        "gain_robustness_mean_auc": {
            k: round(x, 4)
            for k, x in v["gain_robustness_mean_auc"].items()},
        "false_alarm_rate_primary_normals": {
            k: round(x, 4) for k, x in
            v["false_alarm_rate_primary_normals"].items()},
        "pooled_recall": round(
            v["pooled_threshold_metrics"]["recall"], 4),
        "pooled_false_alarm_rate": round(
            v["pooled_threshold_metrics"]["false_alarm_rate"], 4),
    } for name, v in m["models"].items()]
    payload = {
        "experiment": "Paper v5: gain augmentation during training "
                      "(middle path between raw level and "
                      "gain-normalised log-mel)",
        "dataset": m["dataset"],
        "protocol": m["protocol"],
        "models": models,
        "significance": {
            family: {name: {k: c[k] for k in
                            ("mean_diff", "ci95", "wins", "losses",
                             "wilcoxon_p", "wilcoxon_p_holm",
                             "sign_test_p")}
                     for name, c in comps.items()}
            for family, comps in m["significance"].items()},
        "honest_angle": "Synthetic AUC 0.946 collapses on real "
                        "MIMII; absolute level is a brittle shortcut "
                        "under gain change, deleting it costs a "
                        "significant 0.055 AUC (v4). V5 tests gain "
                        "augmentation as the middle path: a learned "
                        "tolerance band around recorded level. No "
                        "SOTA or acceptance claim; DCASE Task 2 is "
                        "established.",
        "notes": m["notes"],
    }
    out = ROOT / "reports" / "dashboard_v5.json"
    out.write_text(json.dumps(payload, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
