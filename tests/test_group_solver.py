"""Checks the exact N-agent blame-shifting results against the hand-derived
numbers from the Part 2 plan (catch_penalty=2.0, blame_cost=0.1): w*~=0.95
for N=2, w*~=2.85 for N=4, and the cheating cutoff moving from 0.313 to
~=0.853 once blame-shifting is worthwhile.
"""
import pytest

from earn_it_honestly.group_solver import (
    blame_shift_w_star,
    blame_shift_worthwhile,
    cheating_cutoff_with_blame,
    effective_catch_penalty,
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
