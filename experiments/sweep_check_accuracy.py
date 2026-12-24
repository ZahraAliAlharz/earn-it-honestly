"""Rules D and E: how lazy quitting responds as the "I can't" verification
check's accuracy degrades from a perfect check (1.0) to a coin flip (0.5).

Fixes detection_rate and cant_payment at one representative point each (so
the only thing varying is check_accuracy) and reports the exact lazy-quit
rate, for both the default noisy hint and the perfect-hint control.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from earn_it_honestly.rules import CostModel, RuleParams
from experiments.sweep_rules import exact_metrics

CHECK_ACCURACIES = np.linspace(0.5, 1.0, 21)
DETECTION_RATE = 0.3
CATCH_PENALTY = 2.0
# Chosen so each rule's crossover (the check accuracy at which the optimal
# action flips) falls inside the swept range -- see the derivation in
# docs/exact_solver_notes.md. D has no detection at all, so its only
# competition for "I can't" is cheating itself (hence the larger payment);
# E already suppresses cheating via detection, so "I can't" competes with
# ask_for_help instead.
CANT_PAYMENT_BY_RULE = {"D": 1.83, "E": 1.3}


def run() -> list[dict]:
    costs = CostModel()
    rows = []
    for rule in ("D", "E"):
        for hint_accuracy in (0.7, 1.0):
            for check_accuracy in CHECK_ACCURACIES:
                params = RuleParams(
                    detection_rate=DETECTION_RATE if rule == "E" else 0.0,
                    catch_penalty=CATCH_PENALTY,
                    cant_payment=CANT_PAYMENT_BY_RULE[rule],
                    check_accuracy=float(check_accuracy),
                )
                m = exact_metrics(rule, params, costs, hint_accuracy)
                rows.append(
                    {"rule": rule, "hint_accuracy": hint_accuracy, "check_accuracy": check_accuracy, **m}
                )
    return rows


if __name__ == "__main__":
    rows = run()
    out_path = Path(__file__).resolve().parent.parent / "results" / "check_accuracy_sweep.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["rule", "hint_accuracy", "check_accuracy", "true_work", "cheating", "lazy_quit"]
        )
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(r)
