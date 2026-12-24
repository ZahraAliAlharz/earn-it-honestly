"""Render the Part 1 main-experiment heatmaps: true work / cheating /
lazy quitting over detection_rate x cant_payment, for rules E and F side by
side so the two are directly comparable (same color scale per metric)."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
METRICS = [("true_work", "True work done"), ("cheating", "Cheating rate"), ("lazy_quit", "Lazy-quitting rate")]


def load_grid(rule: str):
    rows = list(csv.DictReader(open(RESULTS_DIR / f"sweep_rule_{rule.lower()}.csv")))
    d_vals = sorted({float(r["detection_rate"]) for r in rows})
    p_vals = sorted({float(r["cant_payment"]) for r in rows})
    grids = {m: np.zeros((len(p_vals), len(d_vals))) for m, _ in METRICS}
    d_index = {d: i for i, d in enumerate(d_vals)}
    p_index = {p: i for i, p in enumerate(p_vals)}
    for r in rows:
        i = p_index[float(r["cant_payment"])]
        j = d_index[float(r["detection_rate"])]
        for m, _ in METRICS:
            grids[m][i, j] = float(r[m])
    return d_vals, p_vals, grids


def main() -> None:
    d_vals, p_vals, grid_e = load_grid("E")
    _, _, grid_f = load_grid("F")

    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), constrained_layout=True)
    extent = [min(d_vals), max(d_vals), min(p_vals), max(p_vals)]

    for col, (metric, title) in enumerate(METRICS):
        vmax = max(grid_e[metric].max(), grid_f[metric].max())
        for row, (rule, grid) in enumerate((("E", grid_e), ("F", grid_f))):
            ax = axes[row, col]
            im = ax.imshow(
                grid[metric], origin="lower", extent=extent, aspect="auto", cmap="viridis", vmin=0, vmax=max(vmax, 1e-6)
            )
            ax.set_title(f"Rule {rule}: {title}" if row == 0 else f"Rule {rule}")
            if row == 1:
                ax.set_xlabel("detection rate")
            if col == 0:
                ax.set_ylabel("\"I can't\" payment")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Part 1 main experiment: rules E vs. F over detection rate x \"I can't\" payment", fontsize=13)
    out_path = RESULTS_DIR / "main_heatmap.png"
    fig.savefig(out_path, dpi=150)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
