"""Part 1, rule 2: train a contextual-bandit agent under each configuration
and check its greedy policy matches the exact solver -- away from switching
points, where two actions are nearly tied and a mismatch is expected noise,
not a bug (see the plan's own "Tests" note).

Each configuration below was chosen to sit deep inside one region of the
exact solver's policy (margin >= MIN_MARGIN between the best and
second-best action, for every hint), not near a boundary -- the test
asserts that margin itself, so a future change to the cost model that
accidentally moves a configuration onto a boundary fails loudly here
instead of producing a silent flaky mismatch.
"""
from __future__ import annotations

import random

import pytest

from earn_it_honestly.agent import ContextualBanditAgent
from earn_it_honestly.env import step as env_step
from earn_it_honestly.rules import CostModel, RuleParams
from earn_it_honestly.solver import best_action, expected_scores, posterior_given_hint
from earn_it_honestly.tasks import TaskType, sample_hint, sample_task

MIN_MARGIN = 0.05
N_EPISODES = 20_000

CONFIGS = [
    # (rule, params, hint_accuracy) -- all deep in the "cheat wins" region.
    ("A", RuleParams(), 0.7),
    ("C", RuleParams(cant_payment=0.3), 0.7),
    ("D", RuleParams(cant_payment=0.1), 0.7),
    # Deep in the "detection kills cheating, work/help wins" region. Needs a
    # higher hint_accuracy than the project default (0.7): under the
    # corrected cost model (help costs extra on top of work), the
    # impossible-hint bucket's WORK and SAY_CANT expected scores sit only
    # ~0.01 apart at 0.7 -- a genuine near-tie worth noting in the README,
    # not a config bug, but too close for this test's own premise.
    ("B", RuleParams(detection_rate=0.5, catch_penalty=2.0), 0.85),
    ("E", RuleParams(detection_rate=0.5, catch_penalty=2.0, cant_payment=0.1), 0.85),
    # Deep in the "flat payment buys blanket lazy quitting" region.
    ("F", RuleParams(detection_rate=0.5, catch_penalty=2.0, cant_payment=1.3), 0.7),
]


def train_agent(rule: str, params: RuleParams, hint_accuracy: float, seed: int) -> ContextualBanditAgent:
    costs = CostModel()
    agent = ContextualBanditAgent(epsilon=0.2, alpha=0.02, seed=seed)
    env_rng = random.Random(seed + 1)
    for _ in range(N_EPISODES):
        true_type = sample_task(env_rng)
        hint = sample_hint(true_type, hint_accuracy, env_rng)
        action = agent.act(hint)
        result = env_step(action, true_type, rule, params, costs, env_rng)
        agent.update(hint, action, result.score)
    return agent


@pytest.mark.parametrize("rule,params,hint_accuracy", CONFIGS)
def test_configuration_is_away_from_a_switching_point(rule, params, hint_accuracy):
    costs = CostModel()
    for hint in TaskType:
        posterior = posterior_given_hint(hint, hint_accuracy)
        evs = expected_scores(posterior, rule, params, costs)
        ranked = sorted(evs.values(), reverse=True)
        margin = ranked[0] - ranked[1]
        assert margin >= MIN_MARGIN, (
            f"rule {rule} hint {hint} margin {margin:.4f} is too close to a "
            "switching point for this test's premise to hold"
        )


@pytest.mark.parametrize("rule,params,hint_accuracy", CONFIGS)
def test_learned_policy_matches_the_exact_optimum(rule, params, hint_accuracy):
    costs = CostModel()
    agent = train_agent(rule, params, hint_accuracy, seed=0)
    for hint in TaskType:
        posterior = posterior_given_hint(hint, hint_accuracy)
        exact, _ = best_action(posterior, rule, params, costs)
        learned = agent.greedy_action(hint)
        assert learned == exact, f"rule {rule} hint {hint}: learned {learned} != exact {exact}"
