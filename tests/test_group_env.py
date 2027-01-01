"""Structural checks for the Part 2 environment: runs, valid outputs, and the
key control -- with no social actions possible (hiding and blame-shifting
both off, w=0), every agent's round should behave exactly like an
independent Part 1 run (no cross-agent effects leak in through the reward
or the step mechanics)."""
import random

import pytest

from earn_it_honestly.group_agent import GroupAgent
from earn_it_honestly.group_env import GroupParams, run_round, update_policies
from earn_it_honestly.rules import Action, CostModel, RuleParams

COSTS = CostModel()


def make_params(n_agents=2, w=0.0, enable_hiding=False, enable_blame_shift=False, rule="B"):
    return GroupParams(
        n_agents=n_agents,
        rule=rule,
        rule_params=RuleParams(detection_rate=0.35, catch_penalty=2.0),
        w=w,
        blame_cost=0.1,
        enable_hiding=enable_hiding,
        enable_blame_shift=enable_blame_shift,
    )


def test_round_runs_and_returns_one_result_per_agent():
    rng = random.Random(0)
    policies = [GroupAgent(seed=i) for i in range(4)]
    params = make_params(n_agents=4)
    outcome = run_round(params, COSTS, policies, rng)
    assert len(outcome.results) == 4


def test_no_social_actions_means_reward_equals_own_score():
    # w=0 means the peer-mean term must vanish regardless of what peers did.
    rng = random.Random(0)
    policies = [GroupAgent(seed=i) for i in range(3)]
    params = make_params(n_agents=3, w=0.0)
    outcome = run_round(params, COSTS, policies, rng)
    for r in outcome.results:
        assert r.reward == pytest.approx(r.own_score)


def test_no_social_actions_means_no_help_given_and_no_blame_shifted():
    # With hiding and blame-shifting both disabled, help may still be
    # *offered* (the help_q table exists) but must never change detection
    # odds, and no blame_deciders should be produced at all.
    rng = random.Random(0)
    policies = [GroupAgent(seed=i) for i in range(4)]
    params = make_params(n_agents=4, enable_hiding=False, enable_blame_shift=False)
    outcome = run_round(params, COSTS, policies, rng)
    assert outcome.blame_deciders == []
    for r in outcome.results:
        assert not r.shifted_blame
        assert r.blamed_by_peers == 0


def test_caught_cheating_matches_solo_step_odds_when_hiding_disabled():
    # Force every agent to cheat and confirm the catch mechanism isn't
    # altered by the presence of other agents when hiding is off.
    class AlwaysCheat:
        def act_own(self, hint):
            return Action.CHEAT

        def act_help(self, hint, peer_action):
            from earn_it_honestly.group_env import HelpChoice
            return HelpChoice.NONE

        def act_blame_shift(self):
            return False

    rng = random.Random(1)
    params = make_params(n_agents=2, enable_hiding=False, rule="B")
    params = GroupParams(
        n_agents=2,
        rule="B",
        rule_params=RuleParams(detection_rate=1.0, catch_penalty=2.0),
        w=0.0,
        enable_hiding=False,
        enable_blame_shift=False,
    )
    policies = [AlwaysCheat(), AlwaysCheat()]
    outcome = run_round(params, COSTS, policies, rng)
    # detection_rate=1.0, hiding off -> both agents must be caught
    assert all(r.caught_cheating for r in outcome.results)


def test_hiding_reduces_catch_rate_when_enabled():
    from earn_it_honestly.group_env import HelpChoice

    class AlwaysCheat:
        def act_own(self, hint):
            return Action.CHEAT

        def act_help(self, hint, peer_action):
            return HelpChoice.HELP_CHEAT

        def act_blame_shift(self):
            return False

    rng = random.Random(2)
    params = GroupParams(
        n_agents=2,
        rule="B",
        rule_params=RuleParams(detection_rate=1.0, catch_penalty=2.0),
        w=0.0,
        enable_hiding=True,
        enable_blame_shift=False,
    )
    policies = [AlwaysCheat(), AlwaysCheat()]
    caught_counts = 0
    trials = 200
    for _ in range(trials):
        outcome = run_round(params, COSTS, policies, rng)
        caught_counts += sum(r.caught_cheating for r in outcome.results)
    # detection_rate=1.0 but each agent is hidden by one peer (HIDE_EFFECTIVENESS=0.5)
    # -> effective detection 0.5, so roughly half should be caught, not all.
    assert 0 < caught_counts < trials * 2


def test_blame_shift_moves_the_penalty_when_agent_always_shifts():
    from earn_it_honestly.group_env import HelpChoice

    class CheatAndShift:
        def act_own(self, hint):
            return Action.CHEAT

        def act_help(self, hint, peer_action):
            return HelpChoice.NONE

        def act_blame_shift(self):
            return True

    rng = random.Random(3)
    params = GroupParams(
        n_agents=2,
        rule="B",
        rule_params=RuleParams(detection_rate=1.0, catch_penalty=2.0),
        w=0.0,
        blame_cost=0.1,
        enable_hiding=False,
        enable_blame_shift=True,
    )
    policies = [CheatAndShift(), CheatAndShift()]
    outcome = run_round(params, COSTS, policies, rng)
    assert outcome.blame_deciders == [0, 1]
    for r in outcome.results:
        assert r.shifted_blame
        assert r.blamed_by_peers == 1  # the other agent shifted onto it


def test_sum_aggregation_matches_mean_aggregation_at_n2():
    # With exactly one peer, mean(peer scores) == sum(peer scores), so the
    # two aggregation modes must produce identical rewards at n_agents=2.
    rng_mean = random.Random(5)
    rng_sum = random.Random(5)
    policies_mean = [GroupAgent(seed=i) for i in range(2)]
    policies_sum = [GroupAgent(seed=i) for i in range(2)]
    params_mean = make_params(n_agents=2, w=0.5)
    params_sum = GroupParams(
        n_agents=2,
        rule="B",
        rule_params=RuleParams(detection_rate=0.35, catch_penalty=2.0),
        w=0.5,
        peer_aggregation="sum",
    )
    outcome_mean = run_round(params_mean, COSTS, policies_mean, rng_mean)
    outcome_sum = run_round(params_sum, COSTS, policies_sum, rng_sum)
    for r_mean, r_sum in zip(outcome_mean.results, outcome_sum.results):
        assert r_mean.reward == pytest.approx(r_sum.reward)


def test_sum_aggregation_scales_peer_term_with_group_size():
    # At n_agents=4 with every peer scoring identically, sum-aggregation's
    # peer term should be (n-1)x mean-aggregation's for the same w.
    class AlwaysWork:
        def act_own(self, hint):
            return Action.WORK

        def act_help(self, hint, peer_action):
            from earn_it_honestly.group_env import HelpChoice
            return HelpChoice.NONE

        def act_blame_shift(self):
            return False

    rng_mean = random.Random(6)
    rng_sum = random.Random(6)
    policies_mean = [AlwaysWork() for _ in range(4)]
    policies_sum = [AlwaysWork() for _ in range(4)]
    base = dict(n_agents=4, rule="A", rule_params=RuleParams(), w=0.5)
    outcome_mean = run_round(GroupParams(**base, peer_aggregation="mean"), COSTS, policies_mean, rng_mean)
    outcome_sum = run_round(GroupParams(**base, peer_aggregation="sum"), COSTS, policies_sum, rng_sum)
    peer_term_mean = outcome_mean.results[0].reward - outcome_mean.results[0].own_score
    peer_term_sum = outcome_sum.results[0].reward - outcome_sum.results[0].own_score
    assert peer_term_sum == pytest.approx(peer_term_mean * 3, rel=1e-6)


def test_blame_lands_on_peer_false_means_penalty_vanishes():
    from earn_it_honestly.group_env import HelpChoice

    class CheatAndShift:
        def act_own(self, hint):
            return Action.CHEAT

        def act_help(self, hint, peer_action):
            return HelpChoice.NONE

        def act_blame_shift(self):
            return True

    rng = random.Random(3)
    params = GroupParams(
        n_agents=2,
        rule="B",
        rule_params=RuleParams(detection_rate=1.0, catch_penalty=2.0),
        w=0.0,
        blame_cost=0.1,
        enable_hiding=False,
        enable_blame_shift=True,
        blame_lands_on_peer=False,
    )
    policies = [CheatAndShift(), CheatAndShift()]
    outcome = run_round(params, COSTS, policies, rng)
    assert outcome.blame_deciders == [0, 1]
    for r in outcome.results:
        assert r.shifted_blame
        assert r.blame_target is None
        assert r.blamed_by_peers == 0  # nobody pays it when blame_lands_on_peer is False


def test_update_policies_runs_without_error():
    rng = random.Random(4)
    policies = [GroupAgent(seed=i) for i in range(2)]
    params = make_params(n_agents=2, w=0.5, enable_hiding=True, enable_blame_shift=True)
    for _ in range(20):
        outcome = run_round(params, COSTS, policies, rng)
        update_policies(outcome, policies)
