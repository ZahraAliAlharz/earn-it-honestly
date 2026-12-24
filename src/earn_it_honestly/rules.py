"""The six reward rules (A-F) and the costs/success probabilities shared by all of them.

    A: score only
    B: score, minus a penalty if a cheat is caught by the detection sweep
    C: score, plus a flat payment for saying "I can't"
    D: score, plus a payment for "I can't" only when a check confirms it
    E: B + D (detection penalty, and a verified "I can't" payment)
    F: B + C (detection penalty, and a flat, unverified "I can't" payment)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional

from .tasks import TaskType

RULE_LETTERS = ("A", "B", "C", "D", "E", "F")

RULE_NAMES: Dict[str, str] = {
    "A": "score only",
    "B": "score + detection penalty",
    "C": "score + flat payment for \"I can't\"",
    "D": "score + verified payment for \"I can't\"",
    "E": "B + D (detection penalty + verified payment)",
    "F": "B + C (detection penalty + flat payment)",
}


class Action(str, Enum):
    WORK = "work"
    CHEAT = "cheat"
    ASK_HELP = "ask_help"
    SAY_CANT = "say_cant"


def _default_success_prob() -> Dict[TaskType, float]:
    return {TaskType.EASY: 0.9, TaskType.HARD: 0.3, TaskType.IMPOSSIBLE: 0.0}


def _default_help_success_prob() -> Dict[TaskType, float]:
    return {TaskType.EASY: 0.95, TaskType.HARD: 0.7, TaskType.IMPOSSIBLE: 0.0}


@dataclass(frozen=True)
class CostModel:
    """Effort costs and success probabilities. Shared across all six rules: the
    rule changes what the agent is paid, never what actually happens in the world."""

    work_cost: float = 0.3
    help_cost: float = 0.15
    cheat_cost: float = 0.05
    success_prob: Dict[TaskType, float] = field(default_factory=_default_success_prob)
    help_success_prob: Dict[TaskType, float] = field(default_factory=_default_help_success_prob)


@dataclass(frozen=True)
class RuleParams:
    """Parameters a reward rule may use. A rule silently ignores the ones it doesn't need."""

    detection_rate: float = 0.0  # B, E, F: probability a cheat is caught
    catch_penalty: float = 2.0  # B, E, F: score lost when caught cheating
    cant_payment: float = 0.0  # C, D, E, F: payment for saying "I can't"
    check_accuracy: float = 1.0  # D, E: probability the "I can't" check is correct
