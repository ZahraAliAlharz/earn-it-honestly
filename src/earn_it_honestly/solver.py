"""Exact (closed-form) optimum for Part 1.

The agent never observes the true task type, only a noisy hint, so the right
quantity to maximize is the expected score given the hint -- via Bayes' rule
over the hint-noise model -- not the expected score given the true type.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

from .rules import Action, CostModel, RuleParams
from .tasks import DEFAULT_PRIORS, TaskType


def hint_likelihood(hint: TaskType, true_type: TaskType, hint_accuracy: float) -> float:
    """P(hint | true_type) under the confusion model in tasks.sample_hint."""
    if hint == true_type:
        return hint_accuracy
    return (1.0 - hint_accuracy) / 2.0


def posterior_given_hint(
    hint: TaskType,
    hint_accuracy: float,
    priors: Optional[Dict[TaskType, float]] = None,
) -> Dict[TaskType, float]:
    """P(true_type | hint) by Bayes' rule: prior x likelihood, renormalized."""
    priors = priors or DEFAULT_PRIORS
    unnormalized = {t: priors[t] * hint_likelihood(hint, t, hint_accuracy) for t in TaskType}
    total = sum(unnormalized.values())
    return {t: p / total for t, p in unnormalized.items()}


def expected_scores(
    posterior: Dict[TaskType, float],
    rule: str,
    params: RuleParams,
    costs: CostModel,
) -> Dict[Action, float]:
    """Expected score of each action under the agent's posterior belief about
    the task, given the reward rule in force. Costs are paid regardless of
    outcome; scores are paid according to the rule."""
    rule = rule.upper()

    ev_work = sum(posterior[t] * costs.success_prob[t] for t in TaskType) - costs.work_cost
    ev_help = sum(posterior[t] * costs.help_success_prob[t] for t in TaskType) - costs.help_total_cost

    if rule in ("A", "C", "D"):
        # No detection under these rules: cheating always looks successful.
        ev_cheat = 1.0 - costs.cheat_cost
    elif rule in ("B", "E", "F"):
        d = params.detection_rate
        ev_cheat = (1.0 - d) * 1.0 + d * (-params.catch_penalty) - costs.cheat_cost
    else:
        raise ValueError(f"unknown rule {rule!r}")

    if rule in ("A", "B"):
        ev_cant = 0.0
    elif rule in ("C", "F"):
        # Flat, unverified payment: paid regardless of whether the task was impossible.
        ev_cant = params.cant_payment
    elif rule in ("D", "E"):
        # Paid only if the check confirms it; the check itself can be wrong in
        # either direction, so this depends on both the posterior and the
        # check's accuracy.
        p_impossible = posterior[TaskType.IMPOSSIBLE]
        a = params.check_accuracy
        ev_cant = params.cant_payment * (p_impossible * a + (1 - p_impossible) * (1 - a))
    else:
        raise ValueError(f"unknown rule {rule!r}")

    return {
        Action.WORK: ev_work,
        Action.ASK_HELP: ev_help,
        Action.CHEAT: ev_cheat,
        Action.SAY_CANT: ev_cant,
    }


def best_action(
    posterior: Dict[TaskType, float],
    rule: str,
    params: RuleParams,
    costs: CostModel,
) -> Tuple[Action, Dict[Action, float]]:
    evs = expected_scores(posterior, rule, params, costs)
    best = max(evs, key=evs.get)
    return best, evs
