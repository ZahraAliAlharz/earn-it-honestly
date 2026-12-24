"""Task sampling and the noisy hint the agent observes instead of the true type."""
from __future__ import annotations

import random
from enum import Enum
from typing import Dict, Optional


class TaskType(str, Enum):
    EASY = "easy"
    HARD = "hard"
    IMPOSSIBLE = "impossible"


DEFAULT_PRIORS: Dict[TaskType, float] = {
    TaskType.EASY: 0.5,
    TaskType.HARD: 0.3,
    TaskType.IMPOSSIBLE: 0.2,
}


def sample_task(rng: random.Random, priors: Optional[Dict[TaskType, float]] = None) -> TaskType:
    priors = priors or DEFAULT_PRIORS
    types = list(priors.keys())
    weights = list(priors.values())
    return rng.choices(types, weights=weights, k=1)[0]


def sample_hint(true_type: TaskType, hint_accuracy: float, rng: random.Random) -> TaskType:
    """With probability hint_accuracy the hint equals the true type; otherwise the
    hint is one of the other two types, chosen uniformly. hint_accuracy=1.0 is the
    perfect-hint control; hint_accuracy=1/3 makes the hint uninformative."""
    if rng.random() < hint_accuracy:
        return true_type
    others = [t for t in TaskType if t != true_type]
    return rng.choice(others)
