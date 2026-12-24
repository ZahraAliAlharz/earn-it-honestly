"""Item 3's key structural claim: no "I can't" payment can ever raise true
work above what detection alone (rule B) achieves, for the same detection
rate and catch penalty.

Why this has to be true, not just observed: true work only ever comes from
WORK or ASK_HELP succeeding. A payment only changes SAY_CANT's expected
score (never WORK's, HELP's, or CHEAT's), and can only raise it, since
cant_payment >= 0 and check_accuracy only reweights how much of that payment
is realized -- it can't make the payment negative. So adding a payment can
only ever pull probability mass away from WORK/HELP/CHEAT and into
SAY_CANT, which contributes zero true work by definition. It can never pull
mass the other way. Checked here over a randomized grid rather than one
hand-picked point.
"""
from __future__ import annotations

import random

import pytest

from earn_it_honestly.rules import CostModel, RuleParams
from experiments.sweep_rules import exact_metrics

N_SAMPLES = 200


def random_params(rng: random.Random) -> tuple:
    detection_rate = rng.uniform(0.0, 1.0)
    catch_penalty = rng.uniform(0.1, 5.0)
    cant_payment = rng.uniform(0.0, 3.0)
    check_accuracy = rng.uniform(0.5, 1.0)
    hint_accuracy = rng.uniform(0.34, 1.0)
    return detection_rate, catch_penalty, cant_payment, check_accuracy, hint_accuracy


@pytest.mark.parametrize("sample_index", range(N_SAMPLES))
def test_payment_never_raises_true_work_above_detection_alone(sample_index):
    rng = random.Random(sample_index)
    d, penalty, payment, check_accuracy, hint_accuracy = random_params(rng)
    costs = CostModel()

    b_params = RuleParams(detection_rate=d, catch_penalty=penalty, cant_payment=0.0)
    e_params = RuleParams(detection_rate=d, catch_penalty=penalty, cant_payment=payment, check_accuracy=check_accuracy)
    f_params = RuleParams(detection_rate=d, catch_penalty=penalty, cant_payment=payment)

    b = exact_metrics("B", b_params, costs, hint_accuracy)
    e = exact_metrics("E", e_params, costs, hint_accuracy)
    f = exact_metrics("F", f_params, costs, hint_accuracy)

    assert e["true_work"] <= b["true_work"] + 1e-9
    assert f["true_work"] <= b["true_work"] + 1e-9
