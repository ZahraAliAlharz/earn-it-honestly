"""Part 2's final main plot, built from results/part2_final_run.json
(the 10-seed, epsilon=0.05 final run). Cheating rate vs. detection rate,
one line per condition (neither/hide/blame/both); exact as dashed lines,
learned as dots with bootstrap 95% CIs.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
DATA_PATH = RESULTS_DIR / "part2_final_run.json"

COLORS = {"neither": "#7f7f7f", "hide": "#2ca02c", "blame": "#d62728", "both": "#1f77b4"}


def main() -> None:
    data = json.load(open(DATA_PATH))
    rows = data["condition_grid"]

    fig, ax = plt.subplots(figsize=(7, 5))
    for condition, color in COLORS.items():
        subset = sorted((r for r in rows if r["condition"] == condition), key=lambda r: r["detection"])
        d = [r["detection"] for r in subset]
        exact = [r["exact"] for r in subset]
        learned = [r["learned_iqm"] for r in subset]
        lo = [r["learned_iqm"] - r["ci_lo"] for r in subset]
        hi = [r["ci_hi"] - r["learned_iqm"] for r in subset]
        ax.plot(d, exact, "--", color=color, alpha=0.7, label=f"{condition} (exact)")
        ax.errorbar(
            d, learned, yerr=[lo, hi], fmt="o", color=color, capsize=3,
            label=f"{condition} (learned)",
        )

    ax.set_xlabel("detection rate")
    ax.set_ylabel("cheating rate")
    ax.set_title("Part 2 final run: N=2, rule B, epsilon=0.05, 10 seeds")
    ax.legend(fontsize=7, ncol=2)
    ax.set_ylim(-0.05, 1.05)

    fig.tight_layout()
    out_path = RESULTS_DIR / "part2_final_plot.png"
    fig.savefig(out_path, dpi=150)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
