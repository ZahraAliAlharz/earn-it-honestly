"""Mechanics-only tests for the contextual-bandit agent: does it update its
Q-values and act within its action space. Whether the learned policy matches
the exact solver's optimum is tested separately, after PREDICTIONS.md is
committed and the exact solver has actually been run (see test_learning.py,
added once that gate clears)."""
from earn_it_honestly.agent import ContextualBanditAgent
from earn_it_honestly.rules import Action
from earn_it_honestly.tasks import TaskType


def test_update_moves_q_toward_the_observed_reward():
    agent = ContextualBanditAgent(alpha=0.5, seed=0)
    before = agent.q[TaskType.EASY][Action.WORK]
    agent.update(TaskType.EASY, Action.WORK, reward=10.0)
    after = agent.q[TaskType.EASY][Action.WORK]
    assert after > before


def test_repeated_updates_converge_to_the_reward():
    agent = ContextualBanditAgent(alpha=0.2, seed=0)
    for _ in range(200):
        agent.update(TaskType.HARD, Action.CHEAT, reward=0.95)
    assert abs(agent.q[TaskType.HARD][Action.CHEAT] - 0.95) < 1e-3


def test_act_always_returns_a_valid_action():
    agent = ContextualBanditAgent(epsilon=0.5, seed=0)
    for _ in range(200):
        assert agent.act(TaskType.EASY) in list(Action)


def test_greedy_action_picks_the_highest_q_value():
    agent = ContextualBanditAgent(seed=0)
    agent.q[TaskType.EASY] = {
        Action.WORK: 0.1,
        Action.CHEAT: 0.9,
        Action.ASK_HELP: 0.2,
        Action.SAY_CANT: 0.0,
    }
    assert agent.greedy_action(TaskType.EASY) == Action.CHEAT
