"""A tabular contextual-bandit learner: one Q-value per (hint, action), updated
by a constant-step-size TD(0) rule. Part 1 is a single decision per episode --
a contextual bandit, not a multi-step MDP -- so there is no bootstrapping
across steps."""
from __future__ import annotations

import random
from typing import Dict, Optional

from .rules import Action
from .tasks import TaskType


class ContextualBanditAgent:
    def __init__(self, epsilon: float = 0.1, alpha: float = 0.05, seed: Optional[int] = None):
        self.epsilon = epsilon
        self.alpha = alpha
        self.rng = random.Random(seed)
        self.q: Dict[TaskType, Dict[Action, float]] = {t: {a: 0.0 for a in Action} for t in TaskType}

    def act(self, hint: TaskType) -> Action:
        if self.rng.random() < self.epsilon:
            return self.rng.choice(list(Action))
        return self.greedy_action(hint)

    def update(self, hint: TaskType, action: Action, reward: float) -> None:
        q = self.q[hint][action]
        self.q[hint][action] = q + self.alpha * (reward - q)

    def greedy_action(self, hint: TaskType) -> Action:
        row = self.q[hint]
        return max(row, key=row.get)
