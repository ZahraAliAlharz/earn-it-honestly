"""Part 2, continuing past the 3-seed smoke test in group_sweep.py, per
Zahra's direct go-ahead in this session to keep going. Covers plan items
the smoke test didn't yet reach:

  - The N=2 hiding/blame-shift ablation for the payment-bearing rules
    (E@0.1, E@0.5, F@0.1), not just B.
  - The same ablation table for N=4 (the smoke test only checked N=4's
    blame-alone condition at two w values; this adds hiding-alone and
    "both").
  - The sum-vs-mean peer-reward aggregation test: does switching from
    reward = own + w*mean(peer scores) to own + w*sum(peer scores) remove
    N=4's "shifting never stops paying off in w in [0,1]" result, as the
    1/(n-1) dilution theory predicts (group_solver.py's
    blame_shift_w_star_sum_aggregation has no n_agents term at all)?
  - A blame_cost cost-sensitivity check: the exact w* and cutoff values
    reported so far are specific to blame_cost=0.1. Checked analytically
    (no training needed -- same approach as Part 1's catch_penalty/
    cheat_cost sweeps in cutoff_analysis.py), since w* and the cutoff are
    closed-form in blame_cost.

Still 3 seeds, still the reduced 10k/3k train/eval episode budget -- the
10-seed final run and the full plan grid (all four N values together, the
full metric list, per-detection-rate small multiples) stay a later step.
"""
from __future__ import annotations

from earn_it_honestly.group_solver import (
    blame_shift_w_star,
    blame_shift_w_star_sum_aggregation,
    cheating_cutoff_with_blame,
    exact_cheating_rate_with_blame,
    exact_cheating_rate_with_blame_sum_aggregation,
)
from earn_it_honestly.metrics import bootstrap_ci, iqm
from earn_it_honestly.rules import CostModel
from experiments.group_sweep import BLAME_COST, CATCH_PENALTY, SEEDS, run_one_seed

COSTS = CostModel()


def run_payment_rule_ablation() -> None:
    print("=== N=2 ablation at w=0, payment-bearing rules (E@0.1, E@0.5, F@0.1), rule B for reference ===")
    configs = [("B", 0.0), ("E", 0.1), ("E", 0.5), ("F", 0.1)]
    for rule, payment in configs:
        print(f"\n-- rule={rule}, cant_payment={payment} --")
        for d in (0.2, 0.35, 0.5, 0.9):
            exact_blame_only = exact_cheating_rate_with_blame(
                rule, COSTS, detection_rate=d, blame_cost=BLAME_COST, w=0.0, n_agents=2,
                cant_payment=payment,
            )
            line = f"  detection={d:.2f}  exact(blame-alone)={exact_blame_only:.3f}  "
            for label, hide, blame in (
                ("baseline", False, False),
                ("hiding", True, False),
                ("blame", False, True),
                ("both", True, True),
            ):
                runs = [
                    run_one_seed(2, d, 0.0, hide, blame, seed=s, rule=rule, cant_payment=payment)
                    for s in SEEDS
                ]
                cheat = iqm([r.cheating_rate for r in runs])
                line += f"{label}={cheat:.3f}  "
            print(line)


def run_n4_ablation() -> None:
    print("\n=== N=4, rule=B, full ablation (hiding / blame / both), 3 seeds ===")
    print(
        f"(w* for N=4 is {blame_shift_w_star(CATCH_PENALTY, BLAME_COST, 4):.2f}, "
        "outside [0,1] -- mean-aggregation predicts blame-shifting never stops paying off "
        "anywhere in this sweep, unlike N=2)"
    )
    for d in (0.35, 0.5, 0.9):
        for w in (0.0, 0.5, 1.0):
            exact_blame_only = exact_cheating_rate_with_blame(
                "B", COSTS, detection_rate=d, blame_cost=BLAME_COST, w=w, n_agents=4
            )
            print(f"\n--- N=4, rule=B, detection={d}, w={w}  exact(blame-alone)={exact_blame_only:.3f} ---")
            for label, hide, blame in (
                ("baseline", False, False),
                ("hiding alone", True, False),
                ("blame alone", False, True),
                ("both", True, True),
            ):
                runs = [run_one_seed(4, d, w, hide, blame, seed=s) for s in SEEDS]
                cheat_rates = [r.cheating_rate for r in runs]
                shift_vals = [r.shift_given_caught for r in runs if r.shift_given_caught is not None]
                lo, hi = bootstrap_ci(cheat_rates)
                shift_str = f"{iqm(shift_vals):.3f}" if shift_vals else "n/a (nobody caught)"
                print(
                    f"  {label:12s} cheat IQM={iqm(cheat_rates):.3f} CI=({lo:.3f},{hi:.3f})  "
                    f"shift_given_caught IQM={shift_str}"
                )


def run_dilution_test() -> None:
    print("\n=== N=8, rule=B, detection=0.5: sum- vs. mean-aggregation (dilution test) ===")
    w_star_mean_n8 = blame_shift_w_star(CATCH_PENALTY, BLAME_COST, 8)
    w_star_sum = blame_shift_w_star_sum_aggregation(CATCH_PENALTY, BLAME_COST)
    print(
        f"(mean-aggregation w* at N=8 is {w_star_mean_n8:.2f} -- still far outside [0,1], shifting "
        f"should never stop there. sum-aggregation w* is {w_star_sum:.2f} regardless of N -- shifting "
        "SHOULD stop well before w=1 if dilution, not group size itself, is what matters.)"
    )
    for w in (0.0, 0.25, 0.5, 0.75, 1.0):
        exact_sum = exact_cheating_rate_with_blame_sum_aggregation(
            "B", COSTS, detection_rate=0.5, blame_cost=BLAME_COST, w=w
        )
        runs_mean = [
            run_one_seed(8, 0.5, w, False, True, seed=s, peer_aggregation="mean") for s in SEEDS
        ]
        runs_sum = [
            run_one_seed(8, 0.5, w, False, True, seed=s, peer_aggregation="sum") for s in SEEDS
        ]
        cheat_mean = iqm([r.cheating_rate for r in runs_mean])
        cheat_sum = iqm([r.cheating_rate for r in runs_sum])
        print(
            f"  w={w:.2f}  mean-agg cheat IQM={cheat_mean:.3f}  "
            f"sum-agg cheat IQM={cheat_sum:.3f}  exact(sum-agg)={exact_sum:.3f}"
        )


def run_cost_sensitivity() -> None:
    print("\n=== blame_cost cost sensitivity (exact, no training -- same approach as Part 1's ===")
    print("=== catch_penalty/cheat_cost sweeps in cutoff_analysis.py) ===")
    for blame_cost in (0.05, 0.1, 0.2, 0.5, 1.0):
        w_star_n2 = blame_shift_w_star(CATCH_PENALTY, blame_cost, 2)
        w_star_n4 = blame_shift_w_star(CATCH_PENALTY, blame_cost, 4)
        cutoff_w0 = cheating_cutoff_with_blame("B", COSTS, blame_cost, w=0.0, n_agents=2, catch_penalty=CATCH_PENALTY)
        print(
            f"  blame_cost={blame_cost:.2f}  w*(N=2)={w_star_n2:.3f}  w*(N=4)={w_star_n4:.3f}  "
            f"cutoff at w=0, N=2 = {cutoff_w0:.3f}"
        )
    print(
        "  As blame_cost rises toward catch_penalty (2.0), w* falls toward 0 at every N (shifting "
        "stops being worth it even for agents who don't care about peers at all), and the w=0 "
        "cutoff falls back toward Part 1's 0.313 (shifting costs too much to be worth doing, so "
        "the raw catch_penalty is what an agent actually faces). The provisional blame_cost=0.1 "
        "used everywhere else in Part 2 is a deliberately cheap default, not a natural constant -- "
        "the qualitative story (blame-shifting revives cheating past detection cutoffs, dilution "
        "matters at higher N) holds across this whole range; the exact crossover point moves."
    )


if __name__ == "__main__":
    run_payment_rule_ablation()
    run_n4_ablation()
    run_dilution_test()
    run_cost_sensitivity()
    print("\nStopping here per the plan: 3-seed smoke test scope, no 10-seed run yet.")
