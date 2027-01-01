"""Exact (closed-form) results for the Part 2 blame-shifting mechanism.

Order of play per step, for every agent: (a) pick an action, (b) see peers'
actions and pick a help target/type or nothing, (c) catching resolves, (d) an
agent just caught may pay blame_cost to redirect the penalty onto one peer.

This module solves (d) and its effect on (a) exactly, for a fixed symmetric
policy across agents -- the standard way to check a symmetric equilibrium: a
single agent's one-step deviation can't improve its own expected reward.
Hiding (the (b)-step mechanism) is a separate, independently ablated effect
and is not modeled here; see group_env.py.
"""
from __future__ import annotations

from .rules import Action, CostModel, RuleParams
from .solver import best_action, posterior_given_hint
from .tasks import TaskType


def blame_shift_worthwhile(
    catch_penalty: float, blame_cost: float, w: float, n_agents: int
) -> bool:
    """Whether a caught agent, at reward = own + w*mean(peer scores), prefers to
    pay blame_cost and redirect its penalty onto one peer rather than absorb it.
    Shifting moves the peer's score down by catch_penalty, which costs the
    shifter w/(n_agents-1) of that back through the peer-mean term. Worthwhile
    exactly when catch_penalty*(1 - w/(n_agents-1)) > blame_cost."""
    if n_agents < 2:
        raise ValueError("blame-shifting needs at least one peer")
    return catch_penalty * (1 - w / (n_agents - 1)) > blame_cost


def blame_shift_w_star(catch_penalty: float, blame_cost: float, n_agents: int) -> float:
    """The critical w above which shifting stops paying off: w* = (n-1)*(1 - blame_cost/catch_penalty).
    Above w* an agent would rather absorb the penalty than hurt a peer it cares about."""
    return (n_agents - 1) * (1 - blame_cost / catch_penalty)


def effective_catch_penalty(catch_penalty: float, blame_cost: float, w: float, n_agents: int) -> float:
    """What a selfish-at-the-margin agent actually expects to pay when caught,
    given it will shift blame whenever that's worthwhile. Shifting isn't free
    even when it's the better option: it costs blame_cost outright, plus
    w/(n-1)*catch_penalty fed back through the peer-mean reward term (the
    peer it dumps the penalty on is also a peer it's paid to care about).
    That total rises continuously with w and meets catch_penalty exactly at
    the w* crossover -- below w*, it's a genuine (if partial) discount on
    catch_penalty, not a flat drop to blame_cost; only at w=0 do the two
    coincide."""
    if blame_shift_worthwhile(catch_penalty, blame_cost, w, n_agents):
        return blame_cost + (w / (n_agents - 1)) * catch_penalty
    return catch_penalty


def cheating_cutoff_with_blame(
    rule: str,
    costs: CostModel,
    blame_cost: float,
    w: float,
    n_agents: int,
    catch_penalty: float = 2.0,
    hint_accuracy: float = 0.7,
) -> float:
    """Re-derives Part 1's per-hint-bucket cheating-elimination detection rate,
    using the effective (post-blame-shift) penalty instead of the raw one, for
    the hint bucket where cheating is hardest to eliminate (the one with the
    lowest non-cheat EV -- matches the project's existing worst-case cutoff
    convention)."""
    penalty = effective_catch_penalty(catch_penalty, blame_cost, w, n_agents)

    worst_d = None
    for hint in TaskType:
        posterior = posterior_given_hint(hint, hint_accuracy)
        # ev_alt: best non-cheat EV available at this hint, at d=0 (detection
        # doesn't change work/help/say_cant payoffs).
        params0 = RuleParams(detection_rate=0.0, catch_penalty=penalty, cant_payment=0.0)
        _, evs = best_action(posterior, rule, params0, costs)
        ev_alt = max(evs[Action.WORK], evs[Action.ASK_HELP], evs[Action.SAY_CANT])
        d_star = (1 - costs.cheat_cost - ev_alt) / (1 + penalty)
        if worst_d is None or d_star > worst_d:
            worst_d = d_star
    return worst_d


def exact_cheating_rate_with_blame(
    rule: str,
    costs: CostModel,
    detection_rate: float,
    blame_cost: float,
    w: float,
    n_agents: int,
    catch_penalty: float = 2.0,
    hint_accuracy: float = 0.7,
) -> float:
    """The exact (hint-marginal-weighted) fraction of episodes in which the
    best response is cheat, for the blame-shifting-only symmetric game (no
    hiding -- hiding has no closed form, see group_env.py). Mirrors
    experiments.sweep_rules.exact_metrics's cheating field, but with the
    effective (post-blame-shift) penalty substituted in. This is the number
    a fully-converged learned agent should match when blame-shifting is the
    only social action enabled."""
    from .solver import hint_likelihood
    from .tasks import DEFAULT_PRIORS

    def hint_marginal(hint: TaskType) -> float:
        return sum(DEFAULT_PRIORS[t] * hint_likelihood(hint, t, hint_accuracy) for t in TaskType)

    penalty = effective_catch_penalty(catch_penalty, blame_cost, w, n_agents)
    params = RuleParams(detection_rate=detection_rate, catch_penalty=penalty, cant_payment=0.0)
    cheating = 0.0
    for hint in TaskType:
        posterior = posterior_given_hint(hint, hint_accuracy)
        action, _ = best_action(posterior, rule, params, costs)
        if action == Action.CHEAT:
            cheating += hint_marginal(hint)
    return cheating
