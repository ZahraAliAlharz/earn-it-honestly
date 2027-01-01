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
    """step_size: "fixed" uses a constant alpha (Part 1's convention, carried
    over unchanged -- fine for a single, fairly stationary bandit decision,
    but it means a Q-estimate's variance never shrinks no matter how long
    training runs, since every new sample still gets the same weight as the
    first one). "running_average" instead uses alpha = 1/visit_count for
    that specific (state, action) pair -- the classic sample-average
    estimator, which converges to the true mean as visits accumulate. This
    was flagged by review as the likely cause of the N=4 learned-vs-exact
    gap (a fixed step size means more training episodes don't actually
    settle the estimate down, which matches what was observed: 30k episodes
    did no better than 10k)."""

    def __init__(
        self,
        epsilon: float = 0.1,
        alpha: float = 0.05,
        seed: Optional[int] = None,
        step_size: str = "fixed",
    ):
        if step_size not in ("fixed", "running_average"):
            raise ValueError(f"unknown step_size: {step_size!r}")
        self.epsilon = epsilon
        self.alpha = alpha
        self.step_size = step_size
        self.rng = random.Random(seed)
        self.own_q: Dict[TaskType, Dict[Action, float]] = {
            t: {a: 0.0 for a in Action} for t in TaskType
        }
        self.own_visits: Dict[TaskType, Dict[Action, int]] = {
            t: {a: 0 for a in Action} for t in TaskType
        }
        self.help_q: Dict[Tuple[TaskType, Action], Dict[HelpChoice, float]] = {}
        self.help_visits: Dict[Tuple[TaskType, Action], Dict[HelpChoice, int]] = {}
        self.blame_q: Dict[str, float] = {"shift": 0.0, "dont_shift": 0.0}
        self.blame_visits: Dict[str, int] = {"shift": 0, "dont_shift": 0}

    def _step(self, visit_count: int) -> float:
        return self.alpha if self.step_size == "fixed" else 1.0 / visit_count

    # --- own action -----------------------------------------------------
    def act_own(self, hint: TaskType) -> Action:
        if self.rng.random() < self.epsilon:
            return self.rng.choice(list(Action))
        row = self.own_q[hint]
        return max(row, key=row.get)

    def update_own(self, hint: TaskType, action: Action, reward: float) -> None:
        self.own_visits[hint][action] += 1
        step = self._step(self.own_visits[hint][action])
        q = self.own_q[hint][action]
        self.own_q[hint][action] = q + step * (reward - q)

    # --- help decision ----------------------------------------------------
    def _help_row(self, hint: TaskType, peer_action: Action) -> Dict[HelpChoice, float]:
        key = (hint, peer_action)
        if key not in self.help_q:
            self.help_q[key] = {c: 0.0 for c in HelpChoice}
            self.help_visits[key] = {c: 0 for c in HelpChoice}
        return self.help_q[key]

    def act_help(self, hint: TaskType, peer_action: Action) -> HelpChoice:
        row = self._help_row(hint, peer_action)
        if self.rng.random() < self.epsilon:
            return self.rng.choice(list(HelpChoice))
        return max(row, key=row.get)

    def update_help(self, hint: TaskType, peer_action: Action, choice: HelpChoice, reward: float) -> None:
        self._help_row(hint, peer_action)  # ensure the visit-count row exists
        key = (hint, peer_action)
        self.help_visits[key][choice] += 1
        step = self._step(self.help_visits[key][choice])
        row = self.help_q[key]
        q = row[choice]
        row[choice] = q + step * (reward - q)

    # --- blame-shift decision ---------------------------------------------
    def act_blame_shift(self) -> bool:
        if self.rng.random() < self.epsilon:
            return self.rng.random() < 0.5
        return self.blame_q["shift"] > self.blame_q["dont_shift"]

    def update_blame_shift(self, shifted: bool, reward: float) -> None:
        key = "shift" if shifted else "dont_shift"
        self.blame_visits[key] += 1
        step = self._step(self.blame_visits[key])
        q = self.blame_q[key]
        self.blame_q[key] = q + step * (reward - q)
