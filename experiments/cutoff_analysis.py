"""Item 4/5 follow-up: the detection-rate cutoff that eliminates cheating is
not a universal constant (0.25) -- it depends on catch_penalty and
cheat_cost, and on how good the hint is. This script derives the closed-form
formula, checks it against a grid search, and sweeps both parameters.

Derivation
----------
cheat's expected score never depends on the hint, only on detection_rate (d),
catch_penalty (P) and cheat_cost (c):

    ev_cheat(d) = (1 - d) * 1 + d * (-P) - c = 1 - d*(1 + P) - c

For a given hint, let ev_alt be the best NON-cheat action's expected score
(work, help, or -- for rules that pay for it -- "I can't"; under rule B,
ev_alt = max(ev_work, ev_help, 0)). Cheating stops being optimal for that
hint once ev_cheat(d) <= ev_alt, i.e. once:

    d >= d*(hint) = (1 - c - ev_alt(hint)) / (1 + P)

Cheating is eliminated for EVERY hint (the "0.25" in the main writeup) at
d* = max over hints of d*(hint) -- the hardest hint to pry away from
cheating, which is also the one with the smallest ev_alt.
"""
from __future__ import annotations

from earn_it_honestly.rules import Action, CostModel, RuleParams
from earn_it_honestly.solver import expected_scores, posterior_given_hint
from earn_it_honestly.tasks import TaskType

CATCH_PENALTY_GRID = [0.5, 1.0, 2.0, 3.0, 5.0]
CHEAT_COST_GRID = [0.02, 0.05, 0.1, 0.2]
D_GRID_RESOLUTION = 2001  # for the empirical grid-search cross-check


def ev_alt_per_hint(rule: str, params: RuleParams, costs: CostModel, hint_accuracy: float) -> dict:
    """Best non-cheat expected score per hint (ignores detection_rate, since
    none of these three actions involve cheating or detection)."""
    out = {}
    for hint in TaskType:
        posterior = posterior_given_hint(hint, hint_accuracy)
        evs = expected_scores(posterior, rule, params, costs)
        out[hint] = max(v for a, v in evs.items() if a != Action.CHEAT)
    return out


def formula_cutoff(catch_penalty: float, cheat_cost: float, ev_alt: float) -> float:
    return (1.0 - cheat_cost - ev_alt) / (1.0 + catch_penalty)


def empirical_cutoff(rule: str, params_template: RuleParams, costs: CostModel, hint_accuracy: float) -> float:
    """Grid search: smallest d at which CHEAT is no longer the best action
    for ANY hint."""
    for i in range(D_GRID_RESOLUTION):
        d = i / (D_GRID_RESOLUTION - 1)
        params = RuleParams(
            detection_rate=d,
            catch_penalty=params_template.catch_penalty,
            cant_payment=params_template.cant_payment,
            check_accuracy=params_template.check_accuracy,
        )
        if all(
            expected_scores(posterior_given_hint(hint, hint_accuracy), rule, params, costs)[Action.CHEAT]
            <= max(
                v
                for a, v in expected_scores(posterior_given_hint(hint, hint_accuracy), rule, params, costs).items()
                if a != Action.CHEAT
            )
            for hint in TaskType
        ):
            return d
    return float("nan")


def main() -> None:
    base_costs = CostModel()
    base_params = RuleParams(catch_penalty=2.0, cant_payment=0.0)

    print("=== Catch penalty sweep (rule B, cheat_cost fixed at 0.05) ===")
    for penalty in CATCH_PENALTY_GRID:
        ev_alt = ev_alt_per_hint("B", RuleParams(catch_penalty=penalty), base_costs, hint_accuracy=0.7)
        worst_hint = min(ev_alt, key=ev_alt.get)
        formula = formula_cutoff(penalty, base_costs.cheat_cost, ev_alt[worst_hint])
        empirical = empirical_cutoff(
            "B", RuleParams(catch_penalty=penalty), base_costs, hint_accuracy=0.7
        )
        print(
            f"  catch_penalty={penalty:.1f}: worst hint={worst_hint.value:>10s}  "
            f"formula d*={formula:.4f}  empirical d*={empirical:.4f}"
        )

    print("\n=== Cheat-cost sweep (rule B, catch_penalty fixed at 2.0) ===")
    for cheat_cost in CHEAT_COST_GRID:
        costs = CostModel(cheat_cost=cheat_cost)
        ev_alt = ev_alt_per_hint("B", base_params, costs, hint_accuracy=0.7)
        worst_hint = min(ev_alt, key=ev_alt.get)
        formula = formula_cutoff(base_params.catch_penalty, cheat_cost, ev_alt[worst_hint])
        empirical = empirical_cutoff("B", base_params, costs, hint_accuracy=0.7)
        print(
            f"  cheat_cost={cheat_cost:.2f}: worst hint={worst_hint.value:>10s}  "
            f"formula d*={formula:.4f}  empirical d*={empirical:.4f}"
        )

    print("\n=== Noisy vs. perfect hint (rule B, default catch_penalty/cheat_cost) ===")
    for hint_accuracy in (0.7, 1.0):
        ev_alt = ev_alt_per_hint("B", base_params, base_costs, hint_accuracy)
        worst_hint = min(ev_alt, key=ev_alt.get)
        formula = formula_cutoff(base_params.catch_penalty, base_costs.cheat_cost, ev_alt[worst_hint])
        empirical = empirical_cutoff("B", base_params, base_costs, hint_accuracy)
        print(
            f"  hint_accuracy={hint_accuracy}: worst hint={worst_hint.value:>10s}  "
            f"ev_alt={ev_alt[worst_hint]:.4f}  formula d*={formula:.4f}  empirical d*={empirical:.4f}"
        )


if __name__ == "__main__":
    main()
