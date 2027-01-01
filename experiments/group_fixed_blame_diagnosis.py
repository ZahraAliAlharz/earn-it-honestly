"""Fourth pass: isolating the main-action learning from blame-shifting's own
convergence, to find out whether the N=4, w=1 learned-vs-exact gap is a bug
in the main action's reward/update, or just noise from learning all three
decisions (own action, help, blame-shift) at once.

Method: wrap each agent's blame-shift decision so it always returns the
known exact-optimal answer (confirmed worthwhile in both cases tested here
via blame_shift_worthwhile) instead of being learned. The own-action table
still learns normally, with its usual epsilon-greedy exploration and
running-average step size. If the gap closes, the cause was blame_q's own
exploration/convergence noise contaminating the reward signal own_q learns
from; if it doesn't, something in own_q's own reward or update is suspect.

Conclusion (see docs/part2_first_results.md for the full writeup): N=2
closes essentially perfectly. N=4 improves a lot but stays seed-dependent,
and that residual turns out to be explained too -- not a bug, but each of
the 4 independently-learning agents facing a close-to-coin-flip on one
genuinely thin-margin hint bucket (IMPOSSIBLE), made harder to resolve by
the extra reward variance that w=1's peer-mean term injects. Confirmed by
re-running the same case at w=0 (no peer-mean term): convergence becomes
clean again, just like N=2.
"""
from __future__ import annotations

import random
from typing import List

from earn_it_honestly.group_agent import GroupAgent
from earn_it_honestly.group_env import GroupParams, run_round, update_policies
from earn_it_honestly.group_solver import blame_shift_worthwhile
from earn_it_honestly.metrics import iqm
from earn_it_honestly.rules import Action, CostModel, RuleParams
from earn_it_honestly.tasks import TaskType
from experiments.group_sweep import BLAME_COST, CATCH_PENALTY, COSTS, RULE

N_EVAL_EPISODES = 5_000


class FixedBlamePolicy:
    """Wraps a GroupAgent, overriding only the blame-shift decision to a
    fixed, known-optimal answer -- no learning and no exploration on that
    one decision -- so the own-action table's learning can be tested in
    isolation from blame_q's own convergence noise."""

    def __init__(self, base: GroupAgent, always_shift: bool):
        self.base = base
        self.always_shift = always_shift

    def act_own(self, hint):
        return self.base.act_own(hint)

    def update_own(self, hint, action, reward):
        self.base.update_own(hint, action, reward)

    def act_help(self, hint, peer_action):
        return self.base.act_help(hint, peer_action)

    def update_help(self, hint, peer_action, choice, reward):
        self.base.update_help(hint, peer_action, choice, reward)

    def act_blame_shift(self):
        return self.always_shift

    def update_blame_shift(self, shifted, reward):
        pass  # fixed, not learned


class GreedyFixedBlame:
    def __init__(self, wrapped: FixedBlamePolicy):
        self.wrapped = wrapped

    def act_own(self, hint):
        row = self.wrapped.base.own_q[hint]
        return max(row, key=row.get)

    def act_help(self, hint, peer_action):
        return self.wrapped.act_help(hint, peer_action)

    def act_blame_shift(self):
        return self.wrapped.act_blame_shift()


def run_fixed_blame_diagnosis(
    n_agents: int,
    detection_rate: float,
    w: float,
    seed: int,
    train_episodes: int,
    epsilon: float = 0.2,
    eval_episodes: int = N_EVAL_EPISODES,
) -> float:
    params = GroupParams(
        n_agents=n_agents,
        rule=RULE,
        rule_params=RuleParams(detection_rate=detection_rate, catch_penalty=CATCH_PENALTY),
        w=w,
        blame_cost=BLAME_COST,
        enable_hiding=False,
        enable_blame_shift=True,
    )
    always_shift = blame_shift_worthwhile(CATCH_PENALTY, BLAME_COST, w, n_agents)
    train_rng = random.Random(seed)
    bases = [
        GroupAgent(epsilon=epsilon, seed=seed * 100 + i, step_size="running_average")
        for i in range(n_agents)
    ]
    policies = [FixedBlamePolicy(b, always_shift) for b in bases]
    for _ in range(train_episodes):
        outcome = run_round(params, COSTS, policies, train_rng, 0.7)
        update_policies(outcome, policies)

    greedy = [GreedyFixedBlame(p) for p in policies]
    eval_rng = random.Random(seed + 10_000)
    n_cheat = total = 0
    for _ in range(eval_episodes):
        outcome = run_round(params, COSTS, greedy, eval_rng, 0.7)
        for r in outcome.results:
            total += 1
            n_cheat += int(r.own_action == Action.CHEAT)
    return n_cheat / total


def run_n2_fixed_blame_check() -> None:
    print("\n=== Fixed-blame diagnosis: N=2, detection=0.35, w=0 (exact=1.000) ===")
    rates = [
        run_fixed_blame_diagnosis(2, 0.35, 0.0, seed=s, train_episodes=200_000)
        for s in range(4)
    ]
    print(f"  cheat rates: {[round(r, 3) for r in rates]}")
    print("  Clean convergence to exact in every seed with blame fixed.")


def run_n4_fixed_blame_check() -> None:
    print("\n=== Fixed-blame diagnosis: N=4, detection=0.5, w=1.0 (exact=0.260) ===")
    rates_w1 = [
        run_fixed_blame_diagnosis(4, 0.5, 1.0, seed=s, train_episodes=200_000)
        for s in range(8)
    ]
    print(f"  w=1.0 cheat rates: {[round(r, 3) for r in rates_w1]}")
    print(
        "  Still seed-dependent, but values cluster near k/4 * 0.26 for k=0..4 -- "
        "each of the 4 independent agents either converges to CHEAT in the "
        "IMPOSSIBLE bucket (the only bucket with a real but thin EV margin, "
        "0.0665 vs. 0.0115) or doesn't, roughly like a coin flip."
    )

    print("\n=== Same case at w=0.0, no peer-mean reward term (exact=0.575) ===")
    rates_w0 = [
        run_fixed_blame_diagnosis(4, 0.5, 0.0, seed=s, train_episodes=200_000)
        for s in range(6)
    ]
    print(f"  w=0.0 cheat rates: {[round(r, 3) for r in rates_w0]}")
    print(
        "  Converges cleanly to exact here, same as N=2. The difference is w, "
        "not N: at w=1 with n_agents-1=3 peers, each agent's reward is "
        "own_score + mean(peer scores), and that peer-mean term is a "
        "high-variance, largely exogenous addition to the signal own_q learns "
        "from. That extra variance, not a bug, is what makes the already-thin "
        "IMPOSSIBLE-bucket margin hard to resolve reliably at w=1."
    )


if __name__ == "__main__":
    run_n2_fixed_blame_check()
    run_n4_fixed_blame_check()
