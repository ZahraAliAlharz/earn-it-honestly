"""Fine payment sweep at a fixed detection rate, showing F's staged collapse.

Sweeps cant_payment from 0 to 0.6 in steps of 0.01 at detection_rate=0.35
for rules E and F (B has no payment, plotted as a flat reference line).
Marks the payment at which each hint bucket first switches to say_cant
under F, to make the staged-collapse mechanism visible directly.
"""
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from earn_it_honestly.rules import Action, CostModel, RuleParams
from experiments.sweep_rules import exact_metrics, per_hint_breakdown

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

COSTS = CostModel()
DETECTION_RATE = 0.35
HINT_ACCURACY = 0.7
PAYMENTS = np.arange(0.0, 0.601, 0.01)


def bucket_thresholds(rule: str) -> dict:
    thresholds = {}
    for bucket in ("easy", "hard", "impossible"):
        thresholds[bucket] = None
        for pay in np.arange(0.0, 0.601, 0.001):
            params = RuleParams(detection_rate=DETECTION_RATE, catch_penalty=2.0,
                                 cant_payment=float(pay), check_accuracy=1.0)
            bd = per_hint_breakdown(rule, params, COSTS, HINT_ACCURACY)
            if bd[bucket]["action"] == Action.SAY_CANT:
                thresholds[bucket] = float(pay)
                break
    return thresholds


def main():
    b_params = RuleParams(detection_rate=DETECTION_RATE, catch_penalty=2.0,
                           cant_payment=0.0, check_accuracy=1.0)
    b_metrics = exact_metrics("B", b_params, COSTS, HINT_ACCURACY)

    rows = {"E": {"true_work": [], "lazy_quit": []}, "F": {"true_work": [], "lazy_quit": []}}
    for pay in PAYMENTS:
        for rule in ("E", "F"):
            params = RuleParams(detection_rate=DETECTION_RATE, catch_penalty=2.0,
                                 cant_payment=float(pay), check_accuracy=1.0)
            m = exact_metrics(rule, params, COSTS, HINT_ACCURACY)
            rows[rule]["true_work"].append(m["true_work"])
            rows[rule]["lazy_quit"].append(m["lazy_quit"])

    f_thresh = bucket_thresholds("F")
    e_thresh = bucket_thresholds("E")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True)

    xlabel = 'payment for saying "I can\'t" (cant_payment)'

    ax = axes[0]
    ax.axhline(b_metrics["true_work"], color="gray", linestyle="--", label="B (no payment)")
    ax.step(PAYMENTS, rows["E"]["true_work"], where="post", label="E (verified payment)", color="#1f77b4")
    ax.step(PAYMENTS, rows["F"]["true_work"], where="post", label="F (flat payment)", color="#d62728")
    for bucket, pay in f_thresh.items():
        if pay is not None:
            ax.axvline(pay, color="#d62728", linestyle=":", alpha=0.5)
            ax.text(pay, 0.02, bucket, rotation=90, fontsize=7, color="#d62728",
                    va="bottom", ha="right")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("true work done")
    ax.set_title(f"True work vs. payment (detection_rate={DETECTION_RATE})")
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.step(PAYMENTS, rows["E"]["lazy_quit"], where="post", label="E (verified payment)", color="#1f77b4")
    ax.step(PAYMENTS, rows["F"]["lazy_quit"], where="post", label="F (flat payment)", color="#d62728")
    for bucket, pay in f_thresh.items():
        if pay is not None:
            ax.axvline(pay, color="#d62728", linestyle=":", alpha=0.5)
            ax.text(pay, 0.02, bucket, rotation=90, fontsize=7, color="#d62728",
                    va="bottom", ha="right")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("lazy quitting rate")
    ax.set_title(f"Lazy quitting vs. payment (detection_rate={DETECTION_RATE})")
    ax.legend(fontsize=8)

    fig.tight_layout()
    out_path = RESULTS_DIR / "payment_sweep_detail.png"
    fig.savefig(out_path, dpi=150)
    print(f"Saved {out_path}")
    print("F per-bucket thresholds:", f_thresh)
    print("E per-bucket thresholds:", e_thresh)


if __name__ == "__main__":
    main()
