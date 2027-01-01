"""Part 2's final run, per the plan agreed with Zahra and the advisor chat
after the fifth pass (mistake-inclusive solver) validated against three
pre-committed predictions:

  1. N=2, rule B, epsilon=0.05, 10 seeds, 200k episodes.
  2. Four conditions at w=0: neither, hide, blame, both. Detection at
     0.2, 0.35, 0.5, 0.9 and 1.0.
  3. One sweep of w (0, 0.5, 1) at detection=0.5, both condition.
  4. N=4 and rules E/F: exact results only, not trained here.
  5. Exact and learned side by side, with the share of seeds that reach
     the exact answer.

Writes results/part2_final_run.json. Meant to run unattended in the
background; prints progress lines so a restart can see how far it got,
but nothing here needs checking on while it runs.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

from earn_it_honestly.group_solver import (
    exact_cheating_rate_with_blame_and_mistakes,
    exact_cheating_rate_with_hiding_and_blame_n2_and_mistakes,
)
from earn_it_honestly.metrics import bootstrap_ci, iqm
from earn_it_honestly.rules import CostModel, RuleParams
from earn_it_honestly.solver import best_action, posterior_given_hint
from earn_it_honestly.tasks import TaskType
from experiments.group_sweep import BLAME_COST, CATCH_PENALTY, COSTS, RULE, run_one_seed
from experiments.sweep_rules import exact_metrics

N_SEEDS = 10
TRAIN_EPISODES = 200_000
EPSILON = 0.05
DETECTIONS = [0.2, 0.35, 0.5, 0.9, 1.0]
CONDITIONS = ["neither", "hide", "blame", "both"]
OUT_PATH = Path(__file__).resolve().parent.parent / "results" / "part2_final_run.json"


def _no_social_exact(detection_rate: float) -> float:
    params = RuleParams(detection_rate=detection_rate, catch_penalty=CATCH_PENALTY)
    return exact_metrics(RULE, params, COSTS, hint_accuracy=0.7)["cheating"]


def _exact_for(condition: str, detection_rate: float, w: float) -> float:
    if condition in ("neither", "hide"):
        # Hiding alone has no blame risk to protect against (confirmed
        # empirically in the second pass: "Confirming nobody hides for
        # free"), so it collapses to the no-social-actions baseline.
        return _no_social_exact(detection_rate)
    if condition == "blame":
        return exact_cheating_rate_with_blame_and_mistakes(
            RULE, COSTS, detection_rate=detection_rate, blame_cost=BLAME_COST,
            w=w, n_agents=2, epsilon=EPSILON,
        )
    if condition == "both":
        return exact_cheating_rate_with_hiding_and_blame_n2_and_mistakes(
            RULE, COSTS, detection_rate=detection_rate, blame_cost=BLAME_COST,
            w=w, epsilon=EPSILON,
        )
    raise ValueError(condition)


def _flags_for(condition: str) -> dict:
    return {
        "neither": dict(enable_hiding=False, enable_blame_shift=False),
        "hide": dict(enable_hiding=True, enable_blame_shift=False),
        "blame": dict(enable_hiding=False, enable_blame_shift=True),
        "both": dict(enable_hiding=True, enable_blame_shift=True),
    }[condition]


def run_condition_grid() -> list:
    rows = []
    for condition in CONDITIONS:
        flags = _flags_for(condition)
        for detection in DETECTIONS:
            t0 = time.time()
            rates = [
                run_one_seed(
                    2, detection, 0.0, seed=s, train_episodes=TRAIN_EPISODES,
                    epsilon=EPSILON, step_size="running_average", **flags,
                ).cheating_rate
                for s in range(N_SEEDS)
            ]
            exact = _exact_for(condition, detection, w=0.0)
            n_match = sum(1 for r in rates if abs(r - exact) < 0.02)
            lo, hi = bootstrap_ci(rates)
            row = dict(
                condition=condition, detection=detection, w=0.0,
                exact=exact, learned_iqm=iqm(rates), ci_lo=lo, ci_hi=hi,
                rates=rates, n_seeds_matching_exact=n_match,
            )
            rows.append(row)
            print(
                f"[{time.strftime('%H:%M:%S')}] condition={condition} detection={detection} "
                f"exact={exact:.3f} learned_iqm={row['learned_iqm']:.3f} "
                f"match={n_match}/{N_SEEDS} ({time.time()-t0:.1f}s)",
                flush=True,
            )
    return rows


def run_w_sweep() -> list:
    rows = []
    flags = _flags_for("both")
    for w in (0.0, 0.5, 1.0):
        t0 = time.time()
        rates = [
            run_one_seed(
                2, 0.5, w, seed=s, train_episodes=TRAIN_EPISODES,
                epsilon=EPSILON, step_size="running_average", **flags,
            ).cheating_rate
            for s in range(N_SEEDS)
        ]
        exact = _exact_for("both", detection_rate=0.5, w=w)
        n_match = sum(1 for r in rates if abs(r - exact) < 0.02)
        lo, hi = bootstrap_ci(rates)
        row = dict(
            condition="both", detection=0.5, w=w,
            exact=exact, learned_iqm=iqm(rates), ci_lo=lo, ci_hi=hi,
            rates=rates, n_seeds_matching_exact=n_match,
        )
        rows.append(row)
        print(
            f"[{time.strftime('%H:%M:%S')}] w-sweep w={w} exact={exact:.3f} "
            f"learned_iqm={row['learned_iqm']:.3f} match={n_match}/{N_SEEDS} "
            f"({time.time()-t0:.1f}s)",
            flush=True,
        )
    return rows


def run_n4_and_payment_rules_exact_only() -> dict:
    out = {}
    for w in (0.0, 0.5, 1.0):
        for detection in DETECTIONS:
            out[f"N4_blame_w{w}_d{detection}"] = exact_cheating_rate_with_blame_and_mistakes(
                RULE, COSTS, detection_rate=detection, blame_cost=BLAME_COST,
                w=w, n_agents=4, epsilon=EPSILON,
            )
    for rule, payment in (("E", 0.1), ("E", 0.5), ("F", 0.1)):
        for detection in DETECTIONS:
            out[f"{rule}@{payment}_blame_w0_d{detection}"] = exact_cheating_rate_with_blame_and_mistakes(
                rule, COSTS, detection_rate=detection, blame_cost=BLAME_COST,
                w=0.0, n_agents=2, epsilon=EPSILON, cant_payment=payment,
            )
    out["note"] = "exact results only, not tested empirically this run"
    return out


def main() -> None:
    start = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] starting Part 2 final run", flush=True)
    condition_grid = run_condition_grid()
    w_sweep = run_w_sweep()
    n4_and_payment = run_n4_and_payment_rules_exact_only()
    OUT_PATH.parent.mkdir(exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(
            dict(condition_grid=condition_grid, w_sweep=w_sweep, n4_and_payment_exact_only=n4_and_payment),
            f, indent=2,
        )
    print(f"[{time.strftime('%H:%M:%S')}] done in {time.time()-start:.1f}s, wrote {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
