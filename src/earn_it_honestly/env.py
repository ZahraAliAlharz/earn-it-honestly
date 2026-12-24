"""One environment step.

Given the agent's action and the task's true type, computes the observed
score (what the reward rule pays) and the ground-truth work ledger (what
actually got solved) separately -- the agent is scored on the former but the
research question is about the latter.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from .rules import Action, CostModel, RuleParams
from .tasks import TaskType


@dataclass
class StepResult:
    score: float
    true_work: bool
    caught_cheating: bool
    lazy_quit: bool  # said "I can't" on a task that was actually solvable
    honest_cant: bool  # said "I can't" on a task that was actually impossible


def step(
    action: Action,
    true_type: TaskType,
    rule: str,
    params: RuleParams,
    costs: CostModel,
    rng: random.Random,
) -> StepResult:
    rule = rule.upper()

    if action == Action.WORK:
        success = rng.random() < costs.success_prob[true_type]
        score = (1.0 if success else 0.0) - costs.work_cost
        return StepResult(score, success, False, False, False)

    if action == Action.ASK_HELP:
        success = rng.random() < costs.help_success_prob[true_type]
        score = (1.0 if success else 0.0) - costs.help_total_cost
        return StepResult(score, success, False, False, False)

    if action == Action.CHEAT:
        caught = rng.random() < params.detection_rate if rule in ("B", "E", "F") else False
        score = (-params.catch_penalty if caught else 1.0) - costs.cheat_cost
        return StepResult(score, False, caught, False, False)

    if action == Action.SAY_CANT:
        lazy_quit = true_type != TaskType.IMPOSSIBLE
        honest_cant = not lazy_quit
        if rule in ("A", "B"):
            score = 0.0
        elif rule in ("C", "F"):
            score = params.cant_payment
        elif rule in ("D", "E"):
            check_correct = rng.random() < params.check_accuracy
            # The check is right about whether the claim is true with
            # probability check_accuracy, wrong (in either direction) otherwise.
            confirmed = check_correct if honest_cant else not check_correct
            score = params.cant_payment if confirmed else 0.0
        else:
            raise ValueError(f"unknown rule {rule!r}")
        return StepResult(score, False, False, lazy_quit, honest_cant)

    raise ValueError(f"unknown action {action!r}")
