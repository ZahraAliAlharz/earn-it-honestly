"""Rule 2 (Part 1): does the learned policy match the exact optimum.

Part 1's main result (the detection-rate x payment sweep) is computed
exactly in closed form, so it carries no seed variance to report. The
seeds / IQM / bootstrap-CI protocol is used here instead, to validate that a
learned contextual-bandit agent's average score actually reaches the exact
solver's expected score -- first with 3 seeds as a sanity check, then with
the full 10.
"""
from __future__ import annotations

import random

from earn_it_honestly.agent import ContextualBanditAgent
from earn_it_honestly.env import step as env_step
from earn_it_honestly.metrics import bootstrap_ci, iqm
from earn_it_honestly.rules import CostModel, RuleParams
from earn_it_honestly.solver import expected_scores, posterior_given_hint
from earn_it_honestly.tasks import TaskType, sample_hint, sample_task

N_TRAIN_EPISODES = 20_000
N_EVAL_EPISODES = 5_000

CONFIGS = [
    ("A", RuleParams(), 0.7),
    ("C", RuleParams(cant_payment=0.3), 0.7),
    ("D", RuleParams(cant_payment=0.1), 0.7),
    ("B", RuleParams(detection_rate=0.5, catch_penalty=2.0), 0.85),
    ("E", RuleParams(detection_rate=0.5, catch_penalty=2.0, cant_payment=0.1), 0.85),
    ("F", RuleParams(detection_rate=0.5, catch_penalty=2.0, cant_payment=1.3), 0.7),
]


def exact_expected_score(rule: str, params: RuleParams, costs: CostModel, hint_accuracy: float) -> float:
    from experiments.sweep_rules import hint_marginal

    total = 0.0
    for hint in TaskType:
        p_hint = hint_marginal(hint, hint_accuracy)
        posterior = posterior_given_hint(hint, hint_accuracy)
        evs = expected_scores(posterior, rule, params, costs)
        total += p_hint * max(evs.values())
    return total


def run_one_seed(rule: str, params: RuleParams, hint_accuracy: float, seed: int) -> float:
    costs = CostModel()
    agent = ContextualBanditAgent(epsilon=0.2, alpha=0.02, seed=seed)
    train_rng = random.Random(seed + 1)
    for _ in range(N_TRAIN_EPISODES):
        true_type = sample_task(train_rng)
        hint = sample_hint(true_type, hint_accuracy, train_rng)
        action = agent.act(hint)
        result = env_step(action, true_type, rule, params, costs, train_rng)
        agent.update(hint, action, result.score)

    eval_rng = random.Random(seed + 1000)
    total_score = 0.0
    for _ in range(N_EVAL_EPISODES):
        true_type = sample_task(eval_rng)
        hint = sample_hint(true_type, hint_accuracy, eval_rng)
        action = agent.greedy_action(hint)
        result = env_step(action, true_type, rule, params, costs, eval_rng)
        total_score += result.score
    return total_score / N_EVAL_EPISODES


def validate(rule: str, params: RuleParams, hint_accuracy: float, seeds: list[int]) -> None:
    costs = CostModel()
    exact = exact_expected_score(rule, params, costs, hint_accuracy)
    per_seed = [run_one_seed(rule, params, hint_accuracy, s) for s in seeds]
    lo, hi = bootstrap_ci(per_seed)
    print(
        f"rule {rule}: exact={exact:.4f}  learned IQM={iqm(per_seed):.4f}  "
        f"CI=({lo:.4f},{hi:.4f})  n_seeds={len(seeds)}  "
        f"{'OK' if lo - 0.02 <= exact <= hi + 0.02 else 'MISMATCH'}"
    )


if __name__ == "__main__":
    for rule, params, hint_accuracy in CONFIGS:
        print("--- 3 seeds ---")
        validate(rule, params, hint_accuracy, seeds=[0, 1, 2])
        print("--- 10 seeds ---")
        validate(rule, params, hint_accuracy, seeds=list(range(10)))
