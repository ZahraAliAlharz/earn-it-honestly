"""Part 2 main plot: two panels built from the group_full_sweep.py findings.

Left: blame-shifting alone's cheating rate vs. w, N=2 vs. N=4, learned vs.
exact, at detection_rate=0.5, rule B. Shows the dilution effect directly --
N=2's revival collapses toward 0 as w rises (shifting stops paying off
near its w*=0.95), N=4's only partially recedes (w*=2.85 is never reached
in this range).

Right: the dilution test. N=8, rule B, detection_rate=0.5: cheating rate
vs. w under mean- vs. sum-aggregated peer reward. Mean-aggregation's w*
(6.65) is unreached in [0,1], so cheating should stay revived throughout;
sum-aggregation's w* (0.95, no N dependence) is reached quickly, so
cheating should collapse the same way N=2's mean-aggregation case does --
directly testing whether it's the 1/(n-1) dilution, not group size itself,
that sustains blame-shifting's revival of cheating at higher N.

Reduced-scope (3-seed) data, matching group_full_sweep.py -- not the final
10-seed run.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from earn_it_honestly.group_solver import exact_cheating_rate_with_blame, exact_cheating_rate_with_blame_sum_aggregation
from earn_it_honestly.metrics import iqm
from earn_it_honestly.rules import CostModel
from experiments.group_sweep import BLAME_COST, SEEDS, run_one_seed

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

COSTS = CostModel()
DETECTION = 0.5
W_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]


def main() -> None:
    n2_learned, n2_exact = [], []
    n4_learned, n4_exact = [], []
    for w in W_GRID:
        n2_exact.append(exact_cheating_rate_with_blame("B", COSTS, DETECTION, BLAME_COST, w, n_agents=2))
        n4_exact.append(exact_cheating_rate_with_blame("B", COSTS, DETECTION, BLAME_COST, w, n_agents=4))
        n2_learned.append(iqm([
            run_one_seed(2, DETECTION, w, False, True, seed=s).cheating_rate for s in SEEDS
        ]))
        n4_learned.append(iqm([
            run_one_seed(4, DETECTION, w, False, True, seed=s).cheating_rate for s in SEEDS
        ]))

    mean_learned, sum_learned, sum_exact = [], [], []
    for w in W_GRID:
        sum_exact.append(exact_cheating_rate_with_blame_sum_aggregation("B", COSTS, DETECTION, BLAME_COST, w))
        mean_learned.append(iqm([
            run_one_seed(8, DETECTION, w, False, True, seed=s, peer_aggregation="mean").cheating_rate
            for s in SEEDS
        ]))
        sum_learned.append(iqm([
            run_one_seed(8, DETECTION, w, False, True, seed=s, peer_aggregation="sum").cheating_rate
            for s in SEEDS
        ]))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    ax = axes[0]
    ax.plot(W_GRID, n2_exact, "--", color="#1f77b4", label="N=2 exact")
    ax.plot(W_GRID, n2_learned, "o-", color="#1f77b4", label="N=2 learned")
    ax.plot(W_GRID, n4_exact, "--", color="#d62728", label="N=4 exact")
    ax.plot(W_GRID, n4_learned, "o-", color="#d62728", label="N=4 learned")
    ax.set_xlabel("peer-care weight w")
    ax.set_ylabel("cheating rate (blame-shifting alone)")
    ax.set_title(f"Dilution: N=2 vs. N=4 (detection={DETECTION}, rule B)")
    ax.legend(fontsize=8)
    ax.set_ylim(-0.05, 1.05)

    ax = axes[1]
    ax.plot(W_GRID, sum_exact, "--", color="#2ca02c", label="sum-agg exact")
    ax.plot(W_GRID, mean_learned, "o-", color="#7f7f7f", label="mean-agg learned (N=8)")
    ax.plot(W_GRID, sum_learned, "o-", color="#2ca02c", label="sum-agg learned (N=8)")
    ax.set_xlabel("peer-care weight w")
    ax.set_ylabel("cheating rate (blame-shifting alone)")
    ax.set_title(f"N=8: is it dilution, or just group size? (detection={DETECTION})")
    ax.legend(fontsize=8)
    ax.set_ylim(-0.05, 1.05)

    fig.tight_layout()
    out_path = RESULTS_DIR / "part2_main_plot.png"
    fig.savefig(out_path, dpi=150)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
