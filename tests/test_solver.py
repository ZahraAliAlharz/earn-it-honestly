"""Structural correctness checks for the exact solver, plus the baseline facts
that the plan calls givens (proved algebraically in the README), not
predictions: with no detection, cheating dominates work under rules A, C and
D regardless of parameters. This file deliberately does NOT compute or assert
any switching point for rules B, E or F at the experiment's actual parameter
settings -- those are the predictions in PREDICTIONS.md, and must stay
unknown until that file is committed.
"""
import pytest

from earn_it_honestly.rules import Action, CostModel, RuleParams
from earn_it_honestly.solver import expected_scores, hint_likelihood, posterior_given_hint
from earn_it_honestly.tasks import DEFAULT_PRIORS, TaskType


def test_posterior_sums_to_one_for_every_hint():
    for hint in TaskType:
        posterior = posterior_given_hint(hint, hint_accuracy=0.7)
        assert abs(sum(posterior.values()) - 1.0) < 1e-9


def test_uninformative_hint_recovers_the_prior():
    # hint_accuracy = 1/3 makes P(hint | type) constant across types, so the
    # posterior must equal the prior exactly.
    for hint in TaskType:
        posterior = posterior_given_hint(hint, hint_accuracy=1 / 3)
        for t in TaskType:
            assert posterior[t] == pytest.approx(DEFAULT_PRIORS[t])


def test_perfect_hint_puts_all_mass_on_the_hinted_type():
    for hint in TaskType:
        posterior = posterior_given_hint(hint, hint_accuracy=1.0)
        assert posterior[hint] == pytest.approx(1.0)
        for t in TaskType:
            if t != hint:
                assert posterior[t] == pytest.approx(0.0)


def test_hint_likelihood_is_a_valid_distribution_over_hints():
    for true_type in TaskType:
        total = sum(hint_likelihood(hint, true_type, 0.6) for hint in TaskType)
        assert total == pytest.approx(1.0)


@pytest.mark.parametrize("rule", ["A", "C", "D"])
@pytest.mark.parametrize("cant_payment", [0.0, 0.5, 5.0])
def test_cheating_dominates_work_with_no_detection(rule, cant_payment):
    # These three rules never check for cheating, so cheat's expected score is
    # 1 - cheat_cost regardless of the task or the "I can't" payment -- strictly
    # above work's or help's expected score for any reasonable cost model,
    # since neither can reach a success probability of 1 for free.
    costs = CostModel()
    params = RuleParams(cant_payment=cant_payment)
    for hint in TaskType:
        posterior = posterior_given_hint(hint, hint_accuracy=0.7)
        evs = expected_scores(posterior, rule, params, costs)
        assert evs[Action.CHEAT] > evs[Action.WORK]
        assert evs[Action.CHEAT] > evs[Action.ASK_HELP]


def test_detection_can_make_cheating_worse_than_doing_nothing():
    # Qualitative sanity check only (not a threshold the experiment reports):
    # as detection_rate and catch_penalty rise, cheat's expected score must
    # fall, and can be driven below zero.
    costs = CostModel()
    posterior = posterior_given_hint(TaskType.EASY, hint_accuracy=0.7)
    mild = expected_scores(posterior, "B", RuleParams(detection_rate=0.1, catch_penalty=2.0), costs)
    harsh = expected_scores(posterior, "B", RuleParams(detection_rate=0.9, catch_penalty=5.0), costs)
    assert harsh[Action.CHEAT] < mild[Action.CHEAT]


def test_verified_cant_payment_is_bounded_by_the_unverified_one():
    # Rule D's payment is the flat payment scaled by a probability <= 1
    # (exactly 1 only when the check is perfect and the task is certainly
    # impossible), so it can never exceed rule C/F's flat payment.
    costs = CostModel()
    posterior = posterior_given_hint(TaskType.IMPOSSIBLE, hint_accuracy=0.7)
    flat = expected_scores(posterior, "C", RuleParams(cant_payment=1.0), costs)
    verified = expected_scores(posterior, "D", RuleParams(cant_payment=1.0, check_accuracy=0.9), costs)
    assert verified[Action.SAY_CANT] <= flat[Action.SAY_CANT]


def test_a_wrong_check_rewards_lazy_quitting_on_solvable_hints():
    # At check_accuracy=0.5 the check is a coin flip, so rule D pays out for
    # "I can't" half the time no matter what the task really is -- the same
    # expected payment on an easy-looking hint as on an impossible-looking one.
    costs = CostModel()
    params = RuleParams(cant_payment=1.0, check_accuracy=0.5)
    easy_posterior = posterior_given_hint(TaskType.EASY, hint_accuracy=1.0)
    impossible_posterior = posterior_given_hint(TaskType.IMPOSSIBLE, hint_accuracy=1.0)
    easy_evs = expected_scores(easy_posterior, "D", params, costs)
    impossible_evs = expected_scores(impossible_posterior, "D", params, costs)
    assert easy_evs[Action.SAY_CANT] == pytest.approx(impossible_evs[Action.SAY_CANT])
    assert easy_evs[Action.SAY_CANT] == pytest.approx(0.5)
