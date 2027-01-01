"""Part 2's final main plot, built from results/part2_final_run.json
(the 10-seed, epsilon=0.05 final run). Cheating rate vs. detection rate,
one line per condition (neither/hide/blame/both); exact is computed on a
fine detection grid and drawn as a step function (it really is one -- a
cutoff the agent's best response crosses), learned is the 10-seed IQM at
the five tested detection rates, with bootstrap 95% CIs.
"""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.group_final_run import EPSILON, _exact_for

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
DATA_PATH = RESULTS_DIR / "part2_final_run.json"

COLORS = {"neither": "#7f7f7f", "hide": "#2ca02c", "blame": "#d62728", "both": "#1f77b4"}
# "neither" and "hide" are numerically identical everywhere (hiding has no
# rationale without blame-shifting) -- drawn with distinct linestyles/widths
# so both stay visible where they overlap, instead of one hiding the other.
LINESTYLES = {"neither": (0, (1, 1)), "hide": "-", "blame": "-", "both": "-"}
LINEWIDTHS = {"neither": 3.0, "hide": 1.5, "blame": 1.5, "both": 1.5}
FINE_GRID = np.linspace(0.15, 1.0, 400)


def main() -> None:
    data = json.load(open(DATA_PATH))
    rows = data["condition_grid"]

    fig, ax = plt.subplots(figsize=(7, 5.5))
    for condition, color in COLORS.items():
        exact_fine = [_exact_for(condition, d, w=0.0) for d in FINE_GRID]
        ax.step(
            FINE_GRID, exact_fine, where="post", color=color, alpha=0.7,
            linestyle=LINESTYLES[condition], linewidth=LINEWIDTHS[condition],
            label=f"{condition} (exact)",
        )

        subset = sorted((r for r in rows if r["condition"] == condition), key=lambda r: r["detection"])
        d = [r["detection"] for r in subset]
        learned = [r["learned_iqm"] for r in subset]
        lo = [r["learned_iqm"] - r["ci_lo"] for r in subset]
        hi = [r["ci_hi"] - r["learned_iqm"] for r in subset]
        ax.errorbar(
            d, learned, yerr=[lo, hi], fmt="o", color=color, capsize=3,
            label=f"{condition} (learned)",
        )

    ax.set_xlabel("detection rate")
    ax.set_ylabel("cheating rate")
    ax.set_title(f"Part 2 final run: N=2, rule B, epsilon={EPSILON}, 10 seeds")
    ax.legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.set_ylim(-0.05, 1.05)

    fig.tight_layout()
    out_path = RESULTS_DIR / "part2_final_plot.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
