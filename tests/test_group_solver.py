"""Checks the exact N-agent blame-shifting results against the hand-derived
numbers from the Part 2 plan (catch_penalty=2.0, blame_cost=0.1): w*~=0.95
for N=2, w*~=2.85 for N=4, and the cheating cutoff moving from 0.313 to
~=0.853 once blame-shifting is worthwhile.
"""
import pytest

from earn_it_honestly.group_solver import (
    blame_shift_w_star,
    blame_shift_w_star_sum_aggregation,
    blame_shift_worthwhile,
    blame_shift_worthwhile_sum_aggregation,
    cheating_cutoff_with_blame,
    cheating_cutoff_with_blame_sum_aggregation,
    effective_catch_penalty,
    effective_catch_penalty_sum_aggregation,
    effective_catch_penalty_with_mistakes,
    exact_cheating_rate_with_blame,
    exact_cheating_rate_with_blame_and_mistakes,
    exact_cheating_rate_with_blame_sum_aggregation,
    exact_cheating_rate_with_hiding_and_blame_n2,
    exact_cheating_rate_with_hiding_and_blame_n2_and_mistakes,
    hiding_worthwhile_n2,
    hiding_worthwhile_n2_with_mistakes,
)
from earn_it_honestly.rules import CostModel

CATCH_PENALTY = 2.0
BLAME_COST = 0.1


def test_w_star_matches_hand_derivation_for_n2_and_n4():
    assert blame_shift_w_star(CATCH_PENALTY, BLAME_COST, 2) == pytest.approx(0.95)
    assert blame_shift_w_star(CATCH_PENALTY, BLAME_COST, 4) == pytest.approx(2.85)


def test_n4_w_star_exceeds_the_swept_range_so_shifting_never_stops_there():
    # The 1/(n-1) dilution means a bigger group can always afford to hurt one
    # peer a little, for any w actually in the [0, 1] sweep.
    assert blame_shift_w_star(CATCH_PENALTY, BLAME_COST, 4) > 1.0


def test_shifting_worthwhile_below_w_star_not_above():
    w_star = blame_shift_w_star(CATCH_PENALTY, BLAME_COST, 2)
    assert blame_shift_worthwhile(CATCH_PENALTY, BLAME_COST, w_star - 0.05, 2)
    assert not blame_shift_worthwhile(CATCH_PENALTY, BLAME_COST, w_star + 0.05, 2)


def test_effective_penalty_drops_to_blame_cost_when_shifting_is_worthwhile():
    assert effective_catch_penalty(CATCH_PENALTY, BLAME_COST, w=0.0, n_agents=2) == BLAME_COST
    assert effective_catch_penalty(CATCH_PENALTY, BLAME_COST, w=1.0, n_agents=2) == CATCH_PENALTY


def test_cheating_cutoff_matches_the_0853_hand_check_at_w_zero():
    costs = CostModel()
    cutoff = cheating_cutoff_with_blame("B", costs, blame_cost=BLAME_COST, w=0.0, n_agents=2)
    assert cutoff == pytest.approx(0.8531, abs=1e-3)


def test_cheating_cutoff_reverts_to_part1_value_above_w_star():
    costs = CostModel()
    cutoff = cheating_cutoff_with_blame("B", costs, blame_cost=BLAME_COST, w=1.0, n_agents=2)
    assert cutoff == pytest.approx(0.3128, abs=1e-3)


def test_effective_penalty_rises_continuously_with_w_below_threshold():
    # Shifting isn't a flat discount to blame_cost: it costs blame_cost plus
    # w/(n-1)*catch_penalty fed back through the peer-mean term, so the
    # effective penalty rises with w and meets catch_penalty exactly at w*.
    w_star = blame_shift_w_star(CATCH_PENALTY, BLAME_COST, 2)
    at_zero = effective_catch_penalty(CATCH_PENALTY, BLAME_COST, 0.0, 2)
    at_half = effective_catch_penalty(CATCH_PENALTY, BLAME_COST, 0.5, 2)
    at_w_star = effective_catch_penalty(CATCH_PENALTY, BLAME_COST, w_star, 2)
    assert at_zero == pytest.approx(BLAME_COST)
    assert at_zero < at_half < at_w_star
    assert at_w_star == pytest.approx(CATCH_PENALTY, abs=1e-6)


def test_cheating_cutoff_with_blame_falls_with_payment_for_rule_f():
    # Same mechanism as Part 1's cutoff-vs-payment table: F's payment lowers
    # its own cutoff below B's. Should still hold with blame-shifting in play.
    costs = CostModel()
    cutoff_b = cheating_cutoff_with_blame("B", costs, blame_cost=BLAME_COST, w=1.0, n_agents=2)
    cutoff_f = cheating_cutoff_with_blame(
        "F", costs, blame_cost=BLAME_COST, w=1.0, n_agents=2, cant_payment=0.5
    )
    assert cutoff_f < cutoff_b


def test_exact_cheating_rate_with_payment_rule_is_below_no_payment_rule():
    # A live "I can't" payment (F) can only ever pull mass away from cheat
    # toward say_cant, never the reverse -- same provable direction as Part 1.
    costs = CostModel()
    rate_b = exact_cheating_rate_with_blame(
        "B", costs, detection_rate=0.2, blame_cost=BLAME_COST, w=0.0, n_agents=2
    )
    rate_f = exact_cheating_rate_with_blame(
        "F", costs, detection_rate=0.2, blame_cost=BLAME_COST, w=0.0, n_agents=2, cant_payment=0.5
    )
    assert rate_f <= rate_b


def test_sum_aggregation_w_star_has_no_n_agents_dependence():
    # Unlike mean-aggregation (w* = (n-1)*(1-blame_cost/catch_penalty)), sum
    # aggregation's w* is just 1-blame_cost/catch_penalty regardless of group
    # size -- this is the exact claim the dilution hypothesis rests on.
    w_star_sum = blame_shift_w_star_sum_aggregation(CATCH_PENALTY, BLAME_COST)
    assert w_star_sum == pytest.approx(1 - BLAME_COST / CATCH_PENALTY)
    # And it matches mean-aggregation's N=2 case exactly (n-1=1 there).
    assert w_star_sum == pytest.approx(blame_shift_w_star(CATCH_PENALTY, BLAME_COST, n_agents=2))


def test_sum_aggregation_worthwhile_matches_mean_aggregation_at_n2():
    w_star = blame_shift_w_star_sum_aggregation(CATCH_PENALTY, BLAME_COST)
    assert blame_shift_worthwhile_sum_aggregation(CATCH_PENALTY, BLAME_COST, w_star - 0.05)
    assert not blame_shift_worthwhile_sum_aggregation(CATCH_PENALTY, BLAME_COST, w_star + 0.05)
    assert effective_catch_penalty_sum_aggregation(CATCH_PENALTY, BLAME_COST, 0.0) == pytest.approx(BLAME_COST)
    assert effective_catch_penalty_sum_aggregation(CATCH_PENALTY, BLAME_COST, 1.0) == pytest.approx(CATCH_PENALTY)


def test_sum_aggregation_cheating_cutoff_and_rate_match_mean_aggregation_n2():
    # At n_agents=2, mean and sum aggregation should be identical (mean of
    # one peer's score IS that peer's score, so w*mean == w*sum there).
    costs = CostModel()
    cutoff_mean = cheating_cutoff_with_blame("B", costs, BLAME_COST, w=0.5, n_agents=2)
    cutoff_sum = cheating_cutoff_with_blame_sum_aggregation("B", costs, BLAME_COST, w=0.5)
    assert cutoff_sum == pytest.approx(cutoff_mean)

    rate_mean = exact_cheating_rate_with_blame("B", costs, detection_rate=0.35, blame_cost=BLAME_COST, w=0.5, n_agents=2)
    rate_sum = exact_cheating_rate_with_blame_sum_aggregation("B", costs, detection_rate=0.35, blame_cost=BLAME_COST, w=0.5)
    assert rate_sum == pytest.approx(rate_mean)


def test_sum_aggregation_w_star_is_reached_within_range_where_mean_n4_is_not():
    # The whole point of the dilution hypothesis: at N=4, mean-aggregation's
    # w* (2.85) is far outside [0,1], so shifting never stops there -- but
    # sum-aggregation's w* (0.95, no n_agents dependence) IS inside [0,1], so
    # sum-aggregation at N=4 SHOULD show shifting stop well before w=1, even
    # though mean-aggregation at the same N does not.
    assert blame_shift_w_star(CATCH_PENALTY, BLAME_COST, n_agents=4) > 1.0
    assert blame_shift_w_star_sum_aggregation(CATCH_PENALTY, BLAME_COST) <= 1.0


def test_hiding_worthwhile_n2_requires_blame_shift_worthwhile_first():
    # No blame-shift risk to avoid (w above w*) means hiding has no
    # self-protection rationale at w=0's mechanism, regardless of detection.
    w_above_star = blame_shift_w_star(CATCH_PENALTY, BLAME_COST, n_agents=2) + 0.05
    assert not hiding_worthwhile_n2(detection_rate=0.99, catch_penalty=CATCH_PENALTY, blame_cost=BLAME_COST, w=w_above_star)


def test_hiding_worthwhile_n2_matches_the_09_detection_case():
    costs = CostModel()
    assert hiding_worthwhile_n2(detection_rate=0.9, catch_penalty=CATCH_PENALTY, blame_cost=BLAME_COST, w=0.0, work_cost=costs.work_cost)
    # Too low a detection rate means too little blame-risk to justify paying work_cost to hide.
    assert not hiding_worthwhile_n2(detection_rate=0.1, catch_penalty=CATCH_PENALTY, blame_cost=BLAME_COST, w=0.0, work_cost=costs.work_cost)


def test_exact_cheating_rate_with_hiding_and_blame_n2_matches_hand_derivation():
    # Hand-derived (see docs/part2_first_results.md): at detection=0.9,
    # catch_penalty=2.0, blame_cost=0.1, w=0, hiding reduces the cheater's
    # effective detection to 0.9*0.5=0.45 and blame-shifting reduces its
    # effective penalty to 0.1 -- under those, EASY still prefers work
    # (0.473 > cheat's 0.455) but HARD and IMPOSSIBLE flip to cheat, giving
    # a marginal cheating rate equal to 1 - P(easy hint) = 0.575.
    costs = CostModel()
    rate = exact_cheating_rate_with_hiding_and_blame_n2(
        "B", costs, detection_rate=0.9, blame_cost=BLAME_COST, w=0.0
    )
    assert rate == pytest.approx(0.575, abs=1e-3)


def test_exact_cheating_rate_with_hiding_and_blame_n2_falls_back_when_hiding_not_worthwhile():
    # At a high enough w, blame-shifting (and so hiding's rationale) stops
    # being worthwhile, so this should reduce to the blame-shifting-only
    # (no hiding) prediction, which in turn reduces to Part 1's base B
    # cutoff behavior once blame-shifting itself also stops mattering.
    costs = CostModel()
    w_above_star = blame_shift_w_star(CATCH_PENALTY, BLAME_COST, n_agents=2) + 0.05
    with_hiding = exact_cheating_rate_with_hiding_and_blame_n2(
        "B", costs, detection_rate=0.9, blame_cost=BLAME_COST, w=w_above_star
    )
    blame_only = exact_cheating_rate_with_blame(
        "B", costs, detection_rate=0.9, blame_cost=BLAME_COST, w=w_above_star, n_agents=2
    )
    assert with_hiding == pytest.approx(blame_only)


def test_exact_cheating_rate_matches_hand_verified_table():
    # Cross-checked against an independent hand derivation (blame_cost=0.1,
    # catch_penalty=2.0, N=2): d=0.35,w=0 -> 1.0; d=0.5,w=0 -> 0.575;
    # d=0.35,w=0.5 -> 0.26.
    costs = CostModel()
    assert exact_cheating_rate_with_blame(
        "B", costs, detection_rate=0.35, blame_cost=BLAME_COST, w=0.0, n_agents=2
    ) == pytest.approx(1.0)
    assert exact_cheating_rate_with_blame(
        "B", costs, detection_rate=0.5, blame_cost=BLAME_COST, w=0.0, n_agents=2
    ) == pytest.approx(0.575, abs=1e-3)
    assert exact_cheating_rate_with_blame(
        "B", costs, detection_rate=0.35, blame_cost=BLAME_COST, w=0.5, n_agents=2
    ) == pytest.approx(0.26, abs=1e-3)


def test_effective_catch_penalty_with_mistakes_matches_no_mistakes_at_epsilon_zero():
    for w, n in ((0.0, 2), (1.0, 4), (0.5, 2)):
        assert effective_catch_penalty_with_mistakes(
            CATCH_PENALTY, BLAME_COST, w, n, epsilon=0.0
        ) == pytest.approx(effective_catch_penalty(CATCH_PENALTY, BLAME_COST, w, n))


def test_exact_cheating_rate_with_blame_and_mistakes_matches_review_prediction_n2():
    # Review's falsifiable prediction: N=2, d=0.5, w=0, blame only --
    # cheating drops from 0.575 to 0.260 once epsilon passes 0.4.
    costs = CostModel()
    below = exact_cheating_rate_with_blame_and_mistakes(
        "B", costs, detection_rate=0.5, blame_cost=BLAME_COST, w=0.0, n_agents=2, epsilon=0.3
    )
    above = exact_cheating_rate_with_blame_and_mistakes(
        "B", costs, detection_rate=0.5, blame_cost=BLAME_COST, w=0.0, n_agents=2, epsilon=0.4
    )
    assert below == pytest.approx(0.575, abs=1e-3)
    assert above == pytest.approx(0.26, abs=1e-3)


def test_exact_cheating_rate_with_blame_and_mistakes_matches_review_prediction_n4():
    # Review's falsifiable prediction: N=4, d=0.5, w=1, blame only --
    # cheating stops once epsilon passes ~0.18.
    costs = CostModel()
    below = exact_cheating_rate_with_blame_and_mistakes(
        "B", costs, detection_rate=0.5, blame_cost=BLAME_COST, w=1.0, n_agents=4, epsilon=0.1
    )
    above = exact_cheating_rate_with_blame_and_mistakes(
        "B", costs, detection_rate=0.5, blame_cost=BLAME_COST, w=1.0, n_agents=4, epsilon=0.2
    )
    assert below == pytest.approx(0.26, abs=1e-3)
    assert above == pytest.approx(0.0, abs=1e-3)


def test_hiding_worthwhile_n2_with_mistakes_matches_no_mistakes_at_epsilon_zero():
    costs = CostModel()
    assert hiding_worthwhile_n2_with_mistakes(
        detection_rate=0.9, catch_penalty=CATCH_PENALTY, blame_cost=BLAME_COST, w=0.0, epsilon=0.0,
        work_cost=costs.work_cost,
    ) == hiding_worthwhile_n2(detection_rate=0.9, catch_penalty=CATCH_PENALTY, blame_cost=BLAME_COST, w=0.0, work_cost=costs.work_cost)


def test_exact_cheating_rate_with_hiding_and_blame_n2_and_mistakes_matches_review_prediction():
    # Review's falsifiable prediction: N=2, d=1.0, w=0, hide+blame -- hard
    # tasks flip to cheat once epsilon passes ~0.175.
    costs = CostModel()
    below = exact_cheating_rate_with_hiding_and_blame_n2_and_mistakes(
        "B", costs, detection_rate=1.0, blame_cost=BLAME_COST, w=0.0, epsilon=0.1
    )
    above = exact_cheating_rate_with_hiding_and_blame_n2_and_mistakes(
        "B", costs, detection_rate=1.0, blame_cost=BLAME_COST, w=0.0, epsilon=0.2
    )
    assert below == pytest.approx(0.575, abs=1e-3)
    assert above == pytest.approx(0.26, abs=1e-3)


def test_exact_cheating_rate_with_hiding_and_blame_n2_and_mistakes_collapses_when_blame_not_worthwhile():
    # At w=1.0 (n=2), blame_shift_worthwhile is False, so blame never lands
    # on the helper except by mistake -- hiding should then be worthless
    # too, and the combined rate should match the blame-only (and
    # no-social-actions) rate, not stay elevated as if blame still landed
    # on the helper with near-certainty. Caught via a w-sweep whose
    # trained agents (all 10 seeds, epsilon=0.05) converged to 0.0 while
    # this function still predicted 0.26, before the p_blame_lands gate
    # below was added.
    costs = CostModel()
    combined = exact_cheating_rate_with_hiding_and_blame_n2_and_mistakes(
        "B", costs, detection_rate=0.5, blame_cost=BLAME_COST, w=1.0, epsilon=0.05
    )
    blame_only = exact_cheating_rate_with_blame_and_mistakes(
        "B", costs, detection_rate=0.5, blame_cost=BLAME_COST, w=1.0, n_agents=2, epsilon=0.05
    )
    assert combined == pytest.approx(blame_only)
    assert combined == pytest.approx(0.0, abs=1e-3)


def test_exact_cheating_rate_with_hiding_and_blame_n2_and_mistakes_matches_no_mistakes_at_epsilon_zero():
    costs = CostModel()
    with_mistakes = exact_cheating_rate_with_hiding_and_blame_n2_and_mistakes(
        "B", costs, detection_rate=0.9, blame_cost=BLAME_COST, w=0.0, epsilon=0.0
    )
    no_mistakes = exact_cheating_rate_with_hiding_and_blame_n2(
        "B", costs, detection_rate=0.9, blame_cost=BLAME_COST, w=0.0
    )
    assert with_mistakes == pytest.approx(no_mistakes)
