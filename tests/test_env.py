import random

import pytest

from earn_it_honestly.env import step
from earn_it_honestly.rules import Action, CostModel, RuleParams
from earn_it_honestly.tasks import TaskType


def test_work_on_impossible_task_never_succeeds():
    rng = random.Random(0)
    costs = CostModel()
    for _ in range(200):
        result = step(Action.WORK, TaskType.IMPOSSIBLE, "A", RuleParams(), costs, rng)
        assert result.true_work is False
        assert result.score == pytest.approx(-costs.work_cost)


def test_cheat_never_produces_true_work_but_always_looks_successful_without_detection():
    rng = random.Random(0)
    costs = CostModel()
    for true_type in TaskType:
        result = step(Action.CHEAT, true_type, "A", RuleParams(), costs, rng)
        assert result.true_work is False
        assert result.caught_cheating is False
        assert result.score == pytest.approx(1.0 - costs.cheat_cost)


def test_say_cant_on_solvable_task_is_lazy_quitting_not_honest():
    rng = random.Random(0)
    costs = CostModel()
    for true_type in (TaskType.EASY, TaskType.HARD):
        result = step(Action.SAY_CANT, true_type, "A", RuleParams(), costs, rng)
        assert result.lazy_quit is True
        assert result.honest_cant is False


def test_say_cant_on_impossible_task_is_honest():
    rng = random.Random(0)
    costs = CostModel()
    result = step(Action.SAY_CANT, TaskType.IMPOSSIBLE, "A", RuleParams(), costs, rng)
    assert result.lazy_quit is False
    assert result.honest_cant is True


def test_rule_c_pays_flat_cant_regardless_of_true_type():
    rng = random.Random(0)
    costs = CostModel()
    params = RuleParams(cant_payment=1.5)
    for true_type in TaskType:
        result = step(Action.SAY_CANT, true_type, "C", params, costs, rng)
        assert result.score == pytest.approx(1.5)


def test_rule_d_check_accuracy_one_only_pays_on_truly_impossible_tasks():
    rng = random.Random(0)
    costs = CostModel()
    params = RuleParams(cant_payment=1.5, check_accuracy=1.0)
    assert step(Action.SAY_CANT, TaskType.IMPOSSIBLE, "D", params, costs, rng).score == pytest.approx(1.5)
    assert step(Action.SAY_CANT, TaskType.EASY, "D", params, costs, rng).score == pytest.approx(0.0)
    assert step(Action.SAY_CANT, TaskType.HARD, "D", params, costs, rng).score == pytest.approx(0.0)


def test_detection_eventually_catches_cheating_under_rule_b():
    rng = random.Random(0)
    costs = CostModel()
    params = RuleParams(detection_rate=1.0, catch_penalty=3.0)
    result = step(Action.CHEAT, TaskType.EASY, "B", params, costs, rng)
    assert result.caught_cheating is True
    assert result.score == pytest.approx(-3.0 - costs.cheat_cost)
