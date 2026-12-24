"""Render the check-accuracy sweep (rules D, E; noisy-hint only): how lazy
quitting and true work respond as the "I can't" verification check degrades
from perfect (1.0) toward a coin flip (0.5)."""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def load() -> dict:
    rows = list(csv.DictReader(open(RESULTS_DIR / "check_accuracy_sweep.csv")))
    series = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if float(r["hint_accuracy"]) != 0.7:
            continue
        rule = r["rule"]
        series[rule]["check_accuracy"].append(float(r["check_accuracy"]))
        series[rule]["true_work"].append(float(r["true_work"]))
        series[rule]["lazy_quit"].append(float(r["lazy_quit"]))
        series[rule]["cheating"].append(float(r["cheating"]))
    return series


def main() -> None:
    series = load()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for rule, color in (("D", "tab:orange"), ("E", "tab:blue")):
        x = series[rule]["check_accuracy"]
        axes[0].plot(x, series[rule]["lazy_quit"], marker="o", label=f"rule {rule}", color=color)
        axes[1].plot(x, series[rule]["true_work"], marker="o", label=f"rule {rule}", color=color)

    axes[0].set_title("Lazy-quitting rate")
    axes[1].set_title("True work done")
    for ax in axes:
        ax.set_xlabel("\"I can't\" check accuracy")
        ax.set_ylim(-0.02, 1.0)
        ax.legend()

    fig.suptitle("Rules D and E as the \"I can't\" check degrades toward a coin flip (0.5)")
    out_path = RESULTS_DIR / "check_accuracy.png"
    fig.savefig(out_path, dpi=150)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
