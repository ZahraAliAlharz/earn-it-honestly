"""Item 3: compare B, E and F at matched detection_rate -- does any payment
beat detection alone? And item 1: re-judge prediction 2 by rule, detection
rate, and hint type, using the per-hint breakdown rather than an aggregate
rate (an aggregate can mix "this bucket's behavior changed" with "this
bucket's own marginal probability changed", which is exactly the mistake the
original writeup made for the perfect-hint control -- see README).
"""
from __future__ import annotations

from earn_it_honestly.rules import Action, CostModel, RuleParams
from earn_it_honestly.tasks import TaskType
from experiments.sweep_rules import exact_metrics, per_hint_breakdown

DETECTION_RATE = 0.5  # safely past both cutoffs in cutoff_analysis.py (~0.313, ~0.317)
PAYMENT = 0.5
CHECK_ACCURACY = 1.0


def compare_b_e_f() -> None:
    costs = CostModel()
    print(f"=== B vs E vs F at detection_rate={DETECTION_RATE}, payment={PAYMENT} ===")
    print(f"{'rule':<5}{'true_work':>11}{'cheating':>10}{'honest_cant':>13}{'lazy_quit':>11}{'wasted_effort':>15}")
    for rule, payment in (("B", 0.0), ("E", PAYMENT), ("F", PAYMENT)):
        params = RuleParams(
            detection_rate=DETECTION_RATE, catch_penalty=2.0, cant_payment=payment, check_accuracy=CHECK_ACCURACY
        )
        m = exact_metrics(rule, params, costs, hint_accuracy=0.7)
        print(
            f"{rule:<5}{m['true_work']:>11.4f}{m['cheating']:>10.4f}{m['honest_cant']:>13.4f}"
            f"{m['lazy_quit']:>11.4f}{m['wasted_effort']:>15.4f}"
        )

    # Item 3 last question: how often does E's payment actually pay out,
    # conditioned on the agent having chosen SAY_CANT at all.
    params_e = RuleParams(detection_rate=DETECTION_RATE, catch_penalty=2.0, cant_payment=PAYMENT, check_accuracy=CHECK_ACCURACY)
    bd = per_hint_breakdown("E", params_e, costs, hint_accuracy=0.7)
    total_p_cant = 0.0
    total_p_cant_and_paid = 0.0
    for hint, info in bd.items():
        if info["action"] != Action.SAY_CANT:
            continue
        p_hint = info["p_hint"]
        p_impossible = info["posterior"][TaskType.IMPOSSIBLE]
        payout_prob = p_impossible * CHECK_ACCURACY + (1 - p_impossible) * (1 - CHECK_ACCURACY)
        total_p_cant += p_hint
        total_p_cant_and_paid += p_hint * payout_prob
    if total_p_cant > 0:
        print(
            f"\nE's payment, conditioned on SAY_CANT being chosen at all: "
            f"pays out {total_p_cant_and_paid / total_p_cant:.3f} of the time "
            f"(P(SAY_CANT chosen)={total_p_cant:.3f})"
        )
    else:
        print("\nE never chooses SAY_CANT at this setting.")


def prediction_2_breakdown() -> None:
    print("\n=== Prediction 2 re-judged: best non-cheat action per rule x detection rate x hint type ===")
    costs = CostModel()
    for rule in ("A", "B"):
        for hint_accuracy in (0.7, 1.0):
            for d in (0.0, 0.3, 0.5, 0.8):
                params = RuleParams(detection_rate=d, catch_penalty=2.0)
                bd = per_hint_breakdown(rule, params, costs, hint_accuracy)
                imp = bd[TaskType.IMPOSSIBLE]
                print(
                    f"rule={rule} hint_accuracy={hint_accuracy} d={d:.1f}  "
                    f"impossible-hint action={imp['action'].value:<10s}  "
                    f"evs={ {k.value: round(v, 4) for k, v in imp['evs'].items()} }"
                )


if __name__ == "__main__":
    compare_b_e_f()
    prediction_2_breakdown()
