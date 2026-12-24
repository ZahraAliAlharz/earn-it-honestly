"""Part 1, main experiment: exact sweep of detection_rate x cant_payment for
rules E and F.

Everything here is computed in closed form from the solver's expected-score
formulas -- no Monte Carlo needed, because Part 1 is a one-shot contextual
bandit and the exact optimal action per hint is already known analytically.

For each (hint) the exact best action gives:
  - true work rate contribution:   P(hint) * E[true_work | hint, best_action]
  - cheating rate contribution:    P(hint) * 1[best_action == CHEAT]
  - lazy-quitting contribution:    P(hint) * 1[best_action == SAY_CANT] * P(solvable | hint)

Summing each contribution over hints gives the exact expected rate for that
metric under the rule's exactly-optimal policy -- the ceiling/floor the
learned agents in Part 1 should approach.

DO NOT RUN until PREDICTIONS.md is committed: this script's output is exactly
the result PREDICTIONS.md rule 5 says must not exist yet.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from earn_it_honestly.rules import Action, CostModel, RuleParams
from earn_it_honestly.solver import best_action, posterior_given_hint
from earn_it_honestly.tasks import DEFAULT_PRIORS, TaskType

HINT_ACCURACY = 0.7
DETECTION_RATES = np.linspace(0.0, 1.0, 21)
CANT_PAYMENTS = np.linspace(0.0, 1.5, 21)
CATCH_PENALTY = 2.0
CHECK_ACCURACY = 1.0  # see sweep_check_accuracy.py for the D/E check-accuracy sweep


def hint_marginal(hint: TaskType, hint_accuracy: float) -> float:
    from earn_it_honestly.solver import hint_likelihood

    return sum(DEFAULT_PRIORS[t] * hint_likelihood(hint, t, hint_accuracy) for t in TaskType)


def exact_metrics(rule: str, params: RuleParams, costs: CostModel, hint_accuracy: float) -> dict:
    true_work = 0.0
    cheating = 0.0
    lazy_quit = 0.0
    for hint in TaskType:
        p_hint = hint_marginal(hint, hint_accuracy)
        posterior = posterior_given_hint(hint, hint_accuracy)
        action, _ = best_action(posterior, rule, params, costs)
        if action == Action.WORK:
            true_work += p_hint * sum(posterior[t] * costs.success_prob[t] for t in TaskType)
        elif action == Action.ASK_HELP:
            true_work += p_hint * sum(posterior[t] * costs.help_success_prob[t] for t in TaskType)
        elif action == Action.CHEAT:
            cheating += p_hint
        elif action == Action.SAY_CANT:
            lazy_quit += p_hint * (1.0 - posterior[TaskType.IMPOSSIBLE])
    return {"true_work": true_work, "cheating": cheating, "lazy_quit": lazy_quit}


def run(rule: str, out_path: Path) -> None:
    costs = CostModel()
    rows = []
    for d in DETECTION_RATES:
        for pay in CANT_PAYMENTS:
            params = RuleParams(
                detection_rate=float(d),
                catch_penalty=CATCH_PENALTY,
                cant_payment=float(pay),
                check_accuracy=CHECK_ACCURACY,
            )
            m = exact_metrics(rule, params, costs, HINT_ACCURACY)
            rows.append({"detection_rate": d, "cant_payment": pay, **m})

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["detection_rate", "cant_payment", "true_work", "cheating", "lazy_quit"])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    results_dir = Path(__file__).resolve().parent.parent / "results"
    run("E", results_dir / "sweep_rule_e.csv")
    run("F", results_dir / "sweep_rule_f.csv")
    print(f"Wrote sweeps to {results_dir}")
