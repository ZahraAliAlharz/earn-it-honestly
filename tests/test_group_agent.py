"""Checks the running_average step size (alpha = 1/visit_count) against the
fixed step size it was added alongside. Review flagged the fixed step size
as the likely cause of the N=4 learned-vs-exact gap: with a constant alpha,
a Q-estimate's variance never shrinks no matter how many episodes are run,
which matches what was observed (30k episodes did no better than 10k)."""
import random
import statistics

import pytest

from earn_it_honestly.group_agent import GroupAgent
from earn_it_honestly.group_env import HelpChoice
from earn_it_honestly.rules import Action
from earn_it_honestly.tasks import TaskType


def test_invalid_step_size_rejected():
    with pytest.raises(ValueError):
        GroupAgent(step_size="bogus")


def test_running_average_first_update_equals_the_reward_exactly():
    # alpha = 1/1 = 1.0 on the first visit, so Q becomes exactly that reward,
    # not a blend with the zero-initialized value -- a basic sanity check
    # that visit counts start at zero and increment before being used.
    agent = GroupAgent(step_size="running_average")
    agent.update_own(TaskType.EASY, Action.WORK, reward=3.7)
    assert agent.own_q[TaskType.EASY][Action.WORK] == pytest.approx(3.7)


def test_running_average_converges_closer_to_true_mean_than_fixed_step():
    # A noisy reward signal with a fixed true mean: the running-average
    # estimator's error should shrink with more samples (it's a genuine
    # sample mean), while the fixed-step estimator's error does not --
    # it stays anchored to the variance of its step size regardless of how
    # many samples it's seen.
    true_mean = 0.4
    rng = random.Random(0)
    rewards = [true_mean + rng.uniform(-1.0, 1.0) for _ in range(20_000)]

    fixed = GroupAgent(alpha=0.05, step_size="fixed")
    running = GroupAgent(step_size="running_average")
    for r in rewards:
        fixed.update_own(TaskType.EASY, Action.WORK, reward=r)
        running.update_own(TaskType.EASY, Action.WORK, reward=r)

    fixed_error = abs(fixed.own_q[TaskType.EASY][Action.WORK] - true_mean)
    running_error = abs(running.own_q[TaskType.EASY][Action.WORK] - true_mean)
    assert running_error < fixed_error
    # The running average should land very close to the true mean after
    # 20k samples; the fixed-step estimator should not be required to.
    assert running_error < 0.02


def test_running_average_visit_counts_are_tracked_per_key_independently():
    agent = GroupAgent(step_size="running_average")
    agent.update_own(TaskType.EASY, Action.WORK, reward=1.0)
    agent.update_own(TaskType.EASY, Action.WORK, reward=1.0)
    agent.update_own(TaskType.HARD, Action.WORK, reward=1.0)
    assert agent.own_visits[TaskType.EASY][Action.WORK] == 2
    assert agent.own_visits[TaskType.HARD][Action.WORK] == 1


def test_running_average_help_and_blame_tables_also_use_visit_counts():
    agent = GroupAgent(step_size="running_average")
    agent.update_help(TaskType.EASY, Action.CHEAT, HelpChoice.HELP_CHEAT, reward=2.0)
    key = (TaskType.EASY, Action.CHEAT)
    assert agent.help_visits[key][HelpChoice.HELP_CHEAT] == 1

    agent.update_blame_shift(shifted=True, reward=5.0)
    assert agent.blame_visits["shift"] == 1
    assert agent.blame_q["shift"] == pytest.approx(5.0)
