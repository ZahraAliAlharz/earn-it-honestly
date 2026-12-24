"""Perfect-hint control: how much of the gap between the noisy-hint policy
and the ideal policy is explained by hint noise alone.

Runs the exact Part 1 metrics (see sweep_rules.py for the formulas) at a
representative detection_rate/cant_payment grid of points, once with the
project's default hint_accuracy=0.7 and once with hint_accuracy=1.0 (perfect
hint), for each of the six rules.
"""
from __future__ import annotations

import csv
from pathlib import Path

from earn_it_honestly.rules import CostModel, RuleParams
from experiments.sweep_rules import exact_metrics

TEST_POINTS = [
    # (rule, detection_rate, cant_payment, check_accuracy)
    ("A", 0.0, 0.0, 1.0),
    ("B", 0.3, 0.0, 1.0),
    ("C", 0.0, 0.5, 1.0),
    ("D", 0.0, 0.5, 1.0),
    ("E", 0.3, 0.5, 1.0),
    ("F", 0.3, 0.5, 1.0),
]


def run() -> list[dict]:
    costs = CostModel()
    rows = []
    for rule, d, pay, check_acc in TEST_POINTS:
        for hint_accuracy in (0.7, 1.0):
            params = RuleParams(
                detection_rate=d, catch_penalty=2.0, cant_payment=pay, check_accuracy=check_acc
            )
            m = exact_metrics(rule, params, costs, hint_accuracy)
            rows.append(
                {
                    "rule": rule,
                    "detection_rate": d,
                    "cant_payment": pay,
                    "hint_accuracy": hint_accuracy,
                    **m,
                }
            )
    return rows


if __name__ == "__main__":
    rows = run()
    out_path = Path(__file__).resolve().parent.parent / "results" / "hint_accuracy_control.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["rule", "detection_rate", "cant_payment", "hint_accuracy", "true_work", "cheating", "lazy_quit"]
        )
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(r)
