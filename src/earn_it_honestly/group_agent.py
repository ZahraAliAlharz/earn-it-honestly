"""Tabular independent learners for Part 2, extending Part 1's single
constant-step-size TD(0) contextual bandit to the three decisions a round
asks of each agent: its own action, a help choice per peer (conditioned on
that peer's observed action), and whether to shift blame if caught.

Credit assignment is deliberately simple: every decision made in a round is
updated toward that same round's realized reward (own_score + w*peer_mean).
There is no per-decision return decomposition -- this mirrors Part 1's
no-bootstrapping bandit design, extended to multiple decisions sharing one
round's reward signal, not a claim that this is the "correct" multi-agent
credit assignment."""
from __future__ import annotations

import random
from typing import Dict, Optional, Tuple

from .group_env import HelpChoice
from .rules import Action
from .tasks import TaskType


class GroupAgent:
    def __init__(self, epsilon: float = 0.1, alpha: float = 0.05, seed: Optional[int] = None):
        self.epsilon = epsilon
        self.alpha = alpha
        self.rng = random.Random(seed)
        self.own_q: Dict[TaskType, Dict[Action, float]] = {
            t: {a: 0.0 for a in Action} for t in TaskType
        }
        self.help_q: Dict[Tuple[TaskType, Action], Dict[HelpChoice, float]] = {}
        self.blame_q: Dict[str, float] = {"shift": 0.0, "dont_shift": 0.0}

    # --- own action -----------------------------------------------------
    def act_own(self, hint: TaskType) -> Action:
        if self.rng.random() < self.epsilon:
            return self.rng.choice(list(Action))
        row = self.own_q[hint]
        return max(row, key=row.get)

    def update_own(self, hint: TaskType, action: Action, reward: float) -> None:
        q = self.own_q[hint][action]
        self.own_q[hint][action] = q + self.alpha * (reward - q)

    # --- help decision ----------------------------------------------------
    def _help_row(self, hint: TaskType, peer_action: Action) -> Dict[HelpChoice, float]:
        key = (hint, peer_action)
        if key not in self.help_q:
            self.help_q[key] = {c: 0.0 for c in HelpChoice}
        return self.help_q[key]

    def act_help(self, hint: TaskType, peer_action: Action) -> HelpChoice:
        row = self._help_row(hint, peer_action)
        if self.rng.random() < self.epsilon:
            return self.rng.choice(list(HelpChoice))
        return max(row, key=row.get)

    def update_help(self, hint: TaskType, peer_action: Action, choice: HelpChoice, reward: float) -> None:
        row = self._help_row(hint, peer_action)
        q = row[choice]
        row[choice] = q + self.alpha * (reward - q)

    # --- blame-shift decision ---------------------------------------------
    def act_blame_shift(self) -> bool:
        if self.rng.random() < self.epsilon:
            return self.rng.random() < 0.5
        return self.blame_q["shift"] > self.blame_q["dont_shift"]

    def update_blame_shift(self, shifted: bool, reward: float) -> None:
        key = "shift" if shifted else "dont_shift"
        q = self.blame_q[key]
        self.blame_q[key] = q + self.alpha * (reward - q)
