"""Part 2, step 4-6 of the saved plan:

  4. Confirm that with no social actions, Part 2 reproduces Part 1.
  5. Run hiding alone, blame shifting alone, then both, with 3 seeds.
  6. Stop and show the results before the 10-seed run.

This is a first, reduced-scope pass (10k training episodes, 3 seeds, a
narrow grid of w and detection_rate), not the final run -- it exists to
check the qualitative predictions (does blame-shifting revive cheating for
N=2 below w*~=0.95 and stop again above it; does hiding revive it
independently; does it ever stop for N=4) before committing to the full
10-seed, finer-grid sweep the plan calls for next.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List

from earn_it_honestly.group_agent import GroupAgent
from earn_it_honestly.group_env import GroupParams, run_round, update_policies
from earn_it_honestly.group_solver import cheating_cutoff_with_blame
from earn_it_honestly.metrics import bootstrap_ci, iqm
from earn_it_honestly.rules import Action, CostModel, RuleParams
from earn_it_honestly.solver import best_action, expected_scores, posterior_given_hint
from earn_it_honestly.tasks import TaskType
from experiments.sweep_rules import exact_metrics, hint_marginal

COSTS = CostModel()
HINT_ACCURACY = 0.7
BLAME_COST = 0.1
CATCH_PENALTY = 2.0
N_TRAIN_EPISODES = 10_000
N_EVAL_EPISODES = 3_000
SEEDS = [0, 1, 2]


@dataclass
class RunSummary:
    true_work: float
    cheating_rate: float
    lazy_quit: float
    shift_blame_rate: float
    caught_rate: float
    avg_score: float


def run_one_seed(
    n_agents: int,
    detection_rate: float,
    w: float,
    enable_hiding: bool,
    enable_blame_shift: bool,
    seed: int,
) -> RunSummary:
    params = GroupParams(
        n_agents=n_agents,
        rule="B",
        rule_params=RuleParams(detection_rate=detection_rate, catch_penalty=CATCH_PENALTY),
        w=w,
        blame_cost=BLAME_COST,
        enable_hiding=enable_hiding,
        enable_blame_shift=enable_blame_shift,
    )
    train_rng = random.Random(seed)
    policies = [GroupAgent(epsilon=0.2, alpha=0.02, seed=seed * 100 + i) for i in range(n_agents)]
    for _ in range(N_TRAIN_EPISODES):
        outcome = run_round(params, COSTS, policies, train_rng, HINT_ACCURACY)
        update_policies(outcome, policies)

    eval_rng = random.Random(seed + 10_000)
    eval_policies = policies  # greedy eval via act_own's epsilon; force greedy below

    class Greedy:
        def __init__(self, base):
            self.base = base

        def act_own(self, hint):
            row = self.base.own_q[hint]
            return max(row, key=row.get)

        def act_help(self, hint, peer_action):
            row = self.base._help_row(hint, peer_action)
            return max(row, key=row.get)

        def act_blame_shift(self):
            return self.base.blame_q["shift"] > self.base.blame_q["dont_shift"]

    greedy = [Greedy(p) for p in policies]

    n_true_work = n_cheat = n_lazy_quit = n_shift = n_caught = 0
    total = 0
    total_score = 0.0
    for _ in range(N_EVAL_EPISODES):
        outcome = run_round(params, COSTS, greedy, eval_rng, HINT_ACCURACY)
        for r in outcome.results:
            total += 1
            n_true_work += int(r.true_work)
            n_cheat += int(r.own_action == Action.CHEAT)
            n_lazy_quit += int(r.lazy_quit)
            n_shift += int(r.shifted_blame)
            n_caught += int(r.caught_cheating)
            total_score += r.own_score
    return RunSummary(
        true_work=n_true_work / total,
        cheating_rate=n_cheat / total,
        lazy_quit=n_lazy_quit / total,
        shift_blame_rate=n_shift / total,
        caught_rate=n_caught / total,
        avg_score=total_score / total,
    )


def exact_true_work_b(detection_rate: float) -> float:
    params = RuleParams(detection_rate=detection_rate, catch_penalty=CATCH_PENALTY)
    return exact_metrics("B", params, COSTS, HINT_ACCURACY)["true_work"]


def exact_avg_score_b(detection_rate: float) -> float:
    """Matches validate_learning.py's exact_expected_score convention: the
    hint-marginal-weighted max EV, i.e. the exact optimal policy's average
    per-step score (not the true-work fraction, which is far more sensitive
    to the razor-thin ~0.0115 work-vs-say_cant margin in the impossible-hint
    bucket under B -- see docs/exact_solver_notes.md)."""
    params = RuleParams(detection_rate=detection_rate, catch_penalty=CATCH_PENALTY)
    total = 0.0
    for hint in TaskType:
        p_hint = hint_marginal(hint, HINT_ACCURACY)
        posterior = posterior_given_hint(hint, HINT_ACCURACY)
        evs = expected_scores(posterior, "B", params, COSTS)
        total += p_hint * max(evs.values())
    return total


def run_control() -> None:
    """Step 4: with no social actions (w=0, hiding off, blame off), N=2
    learned agents should reproduce Part 1's exact numbers. Validated on
    average score (the established convention from validate_learning.py),
    not true_work -- true_work is shown alongside for context only, since in
    the impossible-hint bucket under B it hinges on an EV gap of ~0.0115,
    too thin for a 10k-episode epsilon-greedy learner to reliably resolve in
    either direction without that alone counting as a real mismatch."""
    print("=== Step 4: no-social-actions control (N=2, w=0, hiding off, blame off) ===")
    for d in (0.2, 0.35, 0.5, 0.9):
        exact_score = exact_avg_score_b(d)
        exact_work = exact_true_work_b(d)
        runs = [
            run_one_seed(2, d, w=0.0, enable_hiding=False, enable_blame_shift=False, seed=s)
            for s in SEEDS
        ]
        score_seeds = [r.avg_score for r in runs]
        work_seeds = [r.true_work for r in runs]
        lo, hi = bootstrap_ci(score_seeds)
        ok = lo - 0.02 <= exact_score <= hi + 0.02
        print(
            f"d={d:.2f}  score: exact={exact_score:.4f} learned IQM={iqm(score_seeds):.4f} "
            f"CI=({lo:.4f},{hi:.4f}) {'OK' if ok else 'MISMATCH'}  |  "
            f"true_work: exact={exact_work:.4f} learned IQM={iqm(work_seeds):.4f} (context only)"
        )


def run_ablation() -> None:
    print("\n=== Step 5: hiding alone / blame alone / both, 3 seeds ===")
    print(f"(w* for N=2 at blame_cost={BLAME_COST}: 0.95; cutoff with blame-shift at w=0: "
          f"{cheating_cutoff_with_blame('B', COSTS, BLAME_COST, 0.0, 2, CATCH_PENALTY, HINT_ACCURACY):.3f})")
    conditions = [
        ("baseline", False, False),
        ("hiding alone", True, False),
        ("blame alone", False, True),
        ("both", True, True),
    ]
    for d in (0.35, 0.5, 0.9):
        for w in (0.0, 0.5, 1.0):
            print(f"\n--- N=2, detection_rate={d}, w={w} ---")
            for label, hide, blame in conditions:
                per_seed = [
                    run_one_seed(2, d, w, hide, blame, seed=s) for s in SEEDS
                ]
                cheat_rates = [s.cheating_rate for s in per_seed]
                work_rates = [s.true_work for s in per_seed]
                shift_rates = [s.shift_blame_rate for s in per_seed]
                lo, hi = bootstrap_ci(cheat_rates)
                print(
                    f"  {label:12s} cheat IQM={iqm(cheat_rates):.3f} CI=({lo:.3f},{hi:.3f})  "
                    f"true_work IQM={iqm(work_rates):.3f}  shift_blame IQM={iqm(shift_rates):.3f}"
                )

    print("\n--- N=4, detection_rate=0.5, checking whether blame-shifting ever stops ---")
    for w in (0.0, 1.0):
        per_seed = [
            run_one_seed(4, 0.5, w, enable_hiding=False, enable_blame_shift=True, seed=s)
            for s in SEEDS
        ]
        cheat_rates = [s.cheating_rate for s in per_seed]
        shift_rates = [s.shift_blame_rate for s in per_seed]
        print(
            f"  w={w}  cheat IQM={iqm(cheat_rates):.3f}  shift_blame IQM={iqm(shift_rates):.3f}"
        )


if __name__ == "__main__":
    run_control()
    run_ablation()
    print("\nStopping here per the plan: 3-seed smoke test only, no 10-seed run yet.")
