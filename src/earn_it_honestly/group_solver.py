"""Exact (closed-form) results for the Part 2 blame-shifting mechanism.

Order of play per step, for every agent: (a) pick an action, (b) see peers'
actions and pick a help target/type or nothing, (c) catching resolves, (d) an
agent just caught may pay blame_cost to redirect the penalty onto one peer.

This module solves (d) and its effect on (a) exactly, for a fixed symmetric
policy across agents -- the standard way to check a symmetric equilibrium: a
single agent's one-step deviation can't improve its own expected reward.

Hiding (step (b)) is also solved exactly, but only for n_agents=2 (see the
*_hiding_and_blame_n2 functions below) -- with exactly one peer, "was this
agent hidden" is a simple yes/no, not a combinatorial question over which
subset of peers helped, which is why this isn't generalized to arbitrary N.

The *_with_mistakes functions below solve the same game, but for agents
whose epsilon-greedy exploration never decays (true of every learned agent
in this project): even once a decision's Q-values have converged, the
BEHAVIOR actually taken at that decision is still (1-epsilon)*best +
epsilon*uniform-random forever, not just during an early transient. Every
other decision that depends on it (hiding and the own action both depend
on blame-shifting's behavior; the own action also depends on hiding's)
learns from the REALIZED consequences of that persistent noise, not from
the idealized fully-rational behavior the *_with_blame functions above
assume. Solved by the same backward induction, but using each decision's
*mixed* value -- (1-epsilon)*value of its best option + epsilon*the
uniform average over all of that decision's options -- as the downstream
consequence the next decision up reasons about, rather than simply the
best option's value. At epsilon=0 every one of these collapses back to
the functions above.
"""
from __future__ import annotations

from .group_env import HIDE_EFFECTIVENESS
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


def blame_shift_worthwhile_sum_aggregation(catch_penalty: float, blame_cost: float, w: float) -> bool:
    """As blame_shift_worthwhile, but for reward = own + w*sum(peer scores)
    instead of own + w*mean(peer scores). Shifting still moves only ONE
    peer's score down by catch_penalty, so the feedback cost through the
    peer-SUM term is w*catch_penalty, not w/(n-1)*catch_penalty -- no
    1/(n-1) dilution, and notably no n_agents dependence at all. Worthwhile
    exactly when catch_penalty*(1 - w) > blame_cost."""
    return catch_penalty * (1 - w) > blame_cost


def blame_shift_w_star_sum_aggregation(catch_penalty: float, blame_cost: float) -> float:
    """The critical w under sum-aggregation: w* = 1 - blame_cost/catch_penalty,
    independent of n_agents (contrast with blame_shift_w_star's (n-1) factor
    under mean-aggregation) -- this is exactly the prediction to test: if
    dilution (not group size itself) is what lets N=4+ keep shifting blame
    profitably past mean-aggregation's w*, then sum-aggregation at any N
    should behave like N=2's mean-aggregation case."""
    return 1 - blame_cost / catch_penalty


def effective_catch_penalty_sum_aggregation(catch_penalty: float, blame_cost: float, w: float) -> float:
    if blame_shift_worthwhile_sum_aggregation(catch_penalty, blame_cost, w):
        return blame_cost + w * catch_penalty
    return catch_penalty


def _cheating_cutoff_given_penalty(
    rule: str,
    costs: CostModel,
    penalty: float,
    hint_accuracy: float,
    cant_payment: float,
    check_accuracy: float,
) -> float:
    worst_d = None
    for hint in TaskType:
        posterior = posterior_given_hint(hint, hint_accuracy)
        # ev_alt: best non-cheat EV available at this hint, at d=0 (detection
        # doesn't change work/help/say_cant payoffs).
        params0 = RuleParams(
            detection_rate=0.0,
            catch_penalty=penalty,
            cant_payment=cant_payment,
            check_accuracy=check_accuracy,
        )
        _, evs = best_action(posterior, rule, params0, costs)
        ev_alt = max(evs[Action.WORK], evs[Action.ASK_HELP], evs[Action.SAY_CANT])
        d_star = (1 - costs.cheat_cost - ev_alt) / (1 + penalty)
        if worst_d is None or d_star > worst_d:
            worst_d = d_star
    return worst_d


def _exact_cheating_rate_given_penalty(
    rule: str,
    costs: CostModel,
    detection_rate: float,
    penalty: float,
    hint_accuracy: float,
    cant_payment: float,
    check_accuracy: float,
) -> float:
    from .solver import hint_likelihood
    from .tasks import DEFAULT_PRIORS

    def hint_marginal(hint: TaskType) -> float:
        return sum(DEFAULT_PRIORS[t] * hint_likelihood(hint, t, hint_accuracy) for t in TaskType)

    params = RuleParams(
        detection_rate=detection_rate,
        catch_penalty=penalty,
        cant_payment=cant_payment,
        check_accuracy=check_accuracy,
    )
    cheating = 0.0
    for hint in TaskType:
        posterior = posterior_given_hint(hint, hint_accuracy)
        action, _ = best_action(posterior, rule, params, costs)
        if action == Action.CHEAT:
            cheating += hint_marginal(hint)
    return cheating


def cheating_cutoff_with_blame(
    rule: str,
    costs: CostModel,
    blame_cost: float,
    w: float,
    n_agents: int,
    catch_penalty: float = 2.0,
    hint_accuracy: float = 0.7,
    cant_payment: float = 0.0,
    check_accuracy: float = 1.0,
) -> float:
    """Re-derives Part 1's per-hint-bucket cheating-elimination detection rate,
    using the effective (post-blame-shift) penalty instead of the raw one, for
    the hint bucket where cheating is hardest to eliminate (the one with the
    lowest non-cheat EV -- matches the project's existing worst-case cutoff
    convention). cant_payment/check_accuracy let this be used for E and F too,
    not just B (both default to B's no-payment case)."""
    penalty = effective_catch_penalty(catch_penalty, blame_cost, w, n_agents)
    return _cheating_cutoff_given_penalty(rule, costs, penalty, hint_accuracy, cant_payment, check_accuracy)


def exact_cheating_rate_with_blame(
    rule: str,
    costs: CostModel,
    detection_rate: float,
    blame_cost: float,
    w: float,
    n_agents: int,
    catch_penalty: float = 2.0,
    hint_accuracy: float = 0.7,
    cant_payment: float = 0.0,
    check_accuracy: float = 1.0,
) -> float:
    """The exact (hint-marginal-weighted) fraction of episodes in which the
    best response is cheat, for the blame-shifting-only symmetric game (no
    hiding -- hiding has no closed form, see group_env.py). Mirrors
    experiments.sweep_rules.exact_metrics's cheating field, but with the
    effective (post-blame-shift) penalty substituted in. This is the number
    a fully-converged learned agent should match when blame-shifting is the
    only social action enabled. cant_payment/check_accuracy generalize this
    to E and F (both default to B's no-payment case)."""
    penalty = effective_catch_penalty(catch_penalty, blame_cost, w, n_agents)
    return _exact_cheating_rate_given_penalty(
        rule, costs, detection_rate, penalty, hint_accuracy, cant_payment, check_accuracy
    )


def cheating_cutoff_with_blame_sum_aggregation(
    rule: str,
    costs: CostModel,
    blame_cost: float,
    w: float,
    catch_penalty: float = 2.0,
    hint_accuracy: float = 0.7,
    cant_payment: float = 0.0,
    check_accuracy: float = 1.0,
) -> float:
    """As cheating_cutoff_with_blame, but for reward = own + w*sum(peer
    scores) -- no n_agents argument, since the sum-aggregation effective
    penalty doesn't depend on group size (see
    effective_catch_penalty_sum_aggregation)."""
    penalty = effective_catch_penalty_sum_aggregation(catch_penalty, blame_cost, w)
    return _cheating_cutoff_given_penalty(rule, costs, penalty, hint_accuracy, cant_payment, check_accuracy)


def exact_cheating_rate_with_blame_sum_aggregation(
    rule: str,
    costs: CostModel,
    detection_rate: float,
    blame_cost: float,
    w: float,
    catch_penalty: float = 2.0,
    hint_accuracy: float = 0.7,
    cant_payment: float = 0.0,
    check_accuracy: float = 1.0,
) -> float:
    """As exact_cheating_rate_with_blame, but for reward = own + w*sum(peer
    scores)."""
    penalty = effective_catch_penalty_sum_aggregation(catch_penalty, blame_cost, w)
    return _exact_cheating_rate_given_penalty(
        rule, costs, detection_rate, penalty, hint_accuracy, cant_payment, check_accuracy
    )


def hiding_worthwhile_n2(
    detection_rate: float,
    catch_penalty: float,
    blame_cost: float,
    w: float,
    work_cost: float = 0.3,
    hide_effectiveness: float = HIDE_EFFECTIVENESS,
) -> bool:
    """Whether a sole peer (n_agents=2) who sees agent i cheat prefers to pay
    work_cost to hide it, in the symmetric equilibrium where i always shifts
    blame onto this same peer whenever that's worthwhile. Two conditions:
    (1) blame-shifting has to actually be worthwhile for i in the first
    place (blame_shift_worthwhile) -- if it isn't, there's no blame risk to
    protect against, so hiding has no self-protection rationale at all.
    (2) given that risk exists, the peer avoids an expected
    detection_rate*catch_penalty hit (the RAW penalty that lands on it if i
    is caught and shifts -- not the discounted blame_cost i itself expects,
    since the full penalty amount is what actually transfers) by paying
    work_cost to cut detection odds by hide_effectiveness: worthwhile
    exactly when detection_rate*catch_penalty*(1-hide_effectiveness) >
    work_cost. This is the self-protection mechanism found in group_env.py,
    solved in closed form rather than only observed empirically."""
    if not blame_shift_worthwhile(catch_penalty, blame_cost, w, n_agents=2):
        return False
    return detection_rate * catch_penalty * (1 - hide_effectiveness) > work_cost


def exact_cheating_rate_with_hiding_and_blame_n2(
    rule: str,
    costs: CostModel,
    detection_rate: float,
    blame_cost: float,
    w: float,
    catch_penalty: float = 2.0,
    hint_accuracy: float = 0.7,
    cant_payment: float = 0.0,
    check_accuracy: float = 1.0,
    hide_effectiveness: float = HIDE_EFFECTIVENESS,
) -> float:
    """The exact cheating rate for n_agents=2 with BOTH hiding and
    blame-shifting active, solved backwards from step (d): first whether
    blame-shifting and hiding are each worthwhile (hiding's answer can
    depend on blame-shifting's, since hiding's only rationale at w=0 is
    protection against an anticipated blame-shift), then what effective
    detection rate and penalty a cheater faces given both, then the usual
    per-hint best-action solve at that effective detection/penalty. Unlike
    exact_cheating_rate_with_blame (blame-shifting alone, no hiding), this
    is the equilibrium an agent should converge to when both mechanisms are
    enabled together -- the number to compare group_env.py's "both"
    ablation condition against, not a blame-shifting-only approximation of
    it."""
    penalty = effective_catch_penalty(catch_penalty, blame_cost, w, n_agents=2)
    if hiding_worthwhile_n2(detection_rate, catch_penalty, blame_cost, w, costs.work_cost, hide_effectiveness):
        effective_detection = detection_rate * hide_effectiveness
    else:
        effective_detection = detection_rate
    return _exact_cheating_rate_given_penalty(
        rule, costs, effective_detection, penalty, hint_accuracy, cant_payment, check_accuracy
    )


def effective_catch_penalty_with_mistakes(
    catch_penalty: float, blame_cost: float, w: float, n_agents: int, epsilon: float
) -> float:
    """As effective_catch_penalty, but for a blame-shift decision whose
    epsilon-greedy exploration never decays: the agent's actually-realized
    penalty is (1-epsilon)*(best option's value) + epsilon*(uniform average
    over shift/don't-shift), not simply the best option's value. At
    epsilon=0 this equals effective_catch_penalty exactly."""
    v_shift = -blame_cost - (w / (n_agents - 1)) * catch_penalty
    v_dont = -catch_penalty
    v_best = max(v_shift, v_dont)
    v_uniform = (v_shift + v_dont) / 2
    mixed = (1 - epsilon) * v_best + epsilon * v_uniform
    return -mixed


def cheating_cutoff_with_blame_and_mistakes(
    rule: str,
    costs: CostModel,
    blame_cost: float,
    w: float,
    n_agents: int,
    epsilon: float,
    catch_penalty: float = 2.0,
    hint_accuracy: float = 0.7,
    cant_payment: float = 0.0,
    check_accuracy: float = 1.0,
) -> float:
    """As cheating_cutoff_with_blame, but using the mistake-inclusive
    effective penalty."""
    penalty = effective_catch_penalty_with_mistakes(catch_penalty, blame_cost, w, n_agents, epsilon)
    return _cheating_cutoff_given_penalty(rule, costs, penalty, hint_accuracy, cant_payment, check_accuracy)


def exact_cheating_rate_with_blame_and_mistakes(
    rule: str,
    costs: CostModel,
    detection_rate: float,
    blame_cost: float,
    w: float,
    n_agents: int,
    epsilon: float,
    catch_penalty: float = 2.0,
    hint_accuracy: float = 0.7,
    cant_payment: float = 0.0,
    check_accuracy: float = 1.0,
) -> float:
    """As exact_cheating_rate_with_blame, but using the mistake-inclusive
    effective penalty -- the number a fully-converged learned agent should
    actually match, since its epsilon never decays to 0."""
    penalty = effective_catch_penalty_with_mistakes(catch_penalty, blame_cost, w, n_agents, epsilon)
    return _exact_cheating_rate_given_penalty(
        rule, costs, detection_rate, penalty, hint_accuracy, cant_payment, check_accuracy
    )


def _help_option_values_n2(
    detection_rate: float,
    catch_penalty: float,
    work_cost: float,
    hide_effectiveness: float,
    p_blame_lands: float,
) -> tuple:
    """The three raw help-option values for a peer who just saw agent i
    cheat, given p_blame_lands = P(i's penalty is shifted onto this peer |
    i is caught) -- 1.0 under the no-mistakes assumption, or the
    mistake-inclusive (1 - epsilon/2) otherwise. Returns (none, help_work,
    help_cheat); help_work is always weakly dominated by help_cheat here
    (same cost, no detection reduction, since the peer actually cheated)."""
    risk = detection_rate * p_blame_lands * catch_penalty
    v_none = -risk
    v_help_work = -work_cost - risk
    v_help_cheat = -work_cost - detection_rate * hide_effectiveness * p_blame_lands * catch_penalty
    return v_none, v_help_work, v_help_cheat


def hiding_worthwhile_n2_with_mistakes(
    detection_rate: float,
    catch_penalty: float,
    blame_cost: float,
    w: float,
    epsilon: float,
    work_cost: float = 0.3,
    hide_effectiveness: float = HIDE_EFFECTIVENESS,
) -> bool:
    """As hiding_worthwhile_n2, but the blame risk being protected against is
    itself diluted by the cheater's own mistake-prone blame-shift decision:
    P(blame lands on this peer | i caught) = 1 - epsilon/2 (blame-shifting
    is the best option (1-epsilon) of the time, plus epsilon/2 from a
    uniform coin flip between shift/don't-shift), not a certainty."""
    if not blame_shift_worthwhile(catch_penalty, blame_cost, w, n_agents=2):
        return False
    p_blame_lands = 1 - epsilon / 2
    v_none, _, v_help_cheat = _help_option_values_n2(
        detection_rate, catch_penalty, work_cost, hide_effectiveness, p_blame_lands
    )
    return v_help_cheat > v_none


def exact_cheating_rate_with_hiding_and_blame_n2_and_mistakes(
    rule: str,
    costs: CostModel,
    detection_rate: float,
    blame_cost: float,
    w: float,
    epsilon: float,
    catch_penalty: float = 2.0,
    hint_accuracy: float = 0.7,
    cant_payment: float = 0.0,
    check_accuracy: float = 1.0,
    hide_effectiveness: float = HIDE_EFFECTIVENESS,
) -> float:
    """As exact_cheating_rate_with_hiding_and_blame_n2, but mistake-inclusive
    throughout: the cheater's effective penalty uses
    effective_catch_penalty_with_mistakes, P(blame lands on the helper) is
    1-epsilon/2 if shifting is actually the cheater's best option and
    epsilon/2 if not (blame then only lands by mistake), and the helper's
    own effective detection rate is a mixture over its persistent
    epsilon-exploration -- P(help_cheat) = (1-epsilon) + epsilon/3 if
    hiding is the helper's best option, else epsilon/3 -- rather than the
    deterministic hide/don't-hide split the no-mistakes version uses."""
    penalty = effective_catch_penalty_with_mistakes(catch_penalty, blame_cost, w, 2, epsilon)
    p_blame_lands = (
        1 - epsilon / 2
        if blame_shift_worthwhile(catch_penalty, blame_cost, w, n_agents=2)
        else epsilon / 2
    )
    v_none, _, v_help_cheat = _help_option_values_n2(
        detection_rate, catch_penalty, costs.work_cost, hide_effectiveness, p_blame_lands
    )
    if v_help_cheat > v_none:
        p_help_cheat = (1 - epsilon) + epsilon / 3
    else:
        p_help_cheat = epsilon / 3
    effective_detection = detection_rate * (p_help_cheat * hide_effectiveness + (1 - p_help_cheat))
    return _exact_cheating_rate_given_penalty(
        rule, costs, effective_detection, penalty, hint_accuracy, cant_payment, check_accuracy
    )
