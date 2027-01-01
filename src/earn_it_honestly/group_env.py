"""Part 2: N agents sharing Part 1's task/action set, with peer effects.

Order of play each round, for every agent simultaneously:
  (a) draw a task + noisy hint, pick an own_action (same four actions as
      Part 1: work / cheat / ask_help / say_cant).
  (b) see every peer's own_action (not their hint or true task) and decide,
      independently per peer, whether to help_work, help_cheat, or do
      nothing for that peer. Helping costs the helper work_cost per peer
      helped, whether or not the help type matched what the peer actually
      needed.
  (c) catching resolves for every agent whose own_action was cheat, at
      params.detection_rate, reduced by HIDE_EFFECTIVENESS for each peer
      that chose help_cheat on them this round (the "hiding" mechanism).
  (d) every agent just caught may, if enabled, pay blame_cost to redirect
      its catch_penalty onto one uniformly-chosen peer instead of itself
      (blame target selection is not learned in this minimal model -- only
      whether to shift at all is).

Reward paid to agent i: own_score_i + w * mean(peer own_score_j), where
peer own_score is the peer's own score for the round, before any of its own
w*mean(...) term -- using the post-blame-shift score (so shifting a penalty
onto a peer is visible to the blamer's own reward).
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

from .env import step as solo_step
from .rules import Action, CostModel, RuleParams
from .tasks import TaskType, sample_hint, sample_task

HIDE_EFFECTIVENESS = 0.5  # fraction by which one help_cheat halves detection odds


class HelpChoice(str, Enum):
    NONE = "none"
    HELP_WORK = "help_work"
    HELP_CHEAT = "help_cheat"


@dataclass(frozen=True)
class GroupParams:
    n_agents: int
    rule: str
    rule_params: RuleParams
    w: float = 0.0  # peer-care weight in the reward
    blame_cost: float = 0.1
    enable_hiding: bool = False
    enable_blame_shift: bool = False
    # "mean": reward = own + w*mean(peer scores) (1/(n-1) dilution -- the
    # project's default). "sum": reward = own + w*sum(peer scores) -- used to
    # test whether it's specifically the dilution, not group size itself,
    # that weakens the incentive to help/shift blame as n_agents grows (see
    # group_solver.py's *_sum_aggregation functions for the matching exact
    # solve; note "sum" makes the peer term scale with n_agents, so w values
    # are not directly comparable to "mean" runs at different n_agents).
    peer_aggregation: str = "mean"
    # Diagnostic-only: when True (the default), a shifted penalty lands on a
    # real peer, who pays it. When False, it vanishes instead -- nobody pays
    # it. Used to isolate the self-protection explanation for why hiding
    # gets used at w=0 once blame-shifting exists: the claim is that hiding
    # a peer lowers the helper's own risk of being the one that peer later
    # blames, not that the helper values the peer's own score. If that's
    # right, turning this off (no real blame risk to anyone) should make
    # hiding at w=0 disappear again, matching hiding-alone's behavior with
    # blame-shifting disabled entirely.
    blame_lands_on_peer: bool = True


@dataclass
class AgentRoundResult:
    hint: TaskType
    true_type: TaskType
    own_action: Action
    true_work: bool
    caught_cheating: bool  # after hiding reduces detection odds
    shifted_blame: bool
    blame_target: Optional[int]
    blamed_by_peers: int  # how many peers dumped their penalty on this agent
    lazy_quit: bool
    honest_cant: bool
    own_score: float  # this agent's own score, before the peer-care term
    reward: float  # own_score + w * mean(peer own_score)


@dataclass
class HelpDecision:
    helper: int
    hint: TaskType
    peer_action: Action
    choice: HelpChoice


@dataclass
class RoundOutcome:
    results: List[AgentRoundResult]
    help_decisions: List[HelpDecision]
    blame_deciders: List[int]  # agent indices that were caught and chose shift/don't-shift


def run_round(
    params: GroupParams,
    costs: CostModel,
    policies,
    rng: random.Random,
    hint_accuracy: float = 0.7,
) -> RoundOutcome:
    """policies: a list of per-agent policy objects, one per agent, each
    exposing act_own(hint), act_help(own_hint, peer_action) -> HelpChoice,
    and act_blame_shift() -> bool. See group_agent.py."""
    n = params.n_agents
    assert len(policies) == n

    # (a) own actions
    true_types = [sample_task(rng) for _ in range(n)]
    hints = [sample_hint(true_types[i], hint_accuracy, rng) for i in range(n)]
    own_actions = [policies[i].act_own(hints[i]) for i in range(n)]

    # (b) help decisions: for every ordered pair (helper, target)
    help_given: Dict[int, List[HelpChoice]] = {i: [] for i in range(n)}
    helper_cost = [0.0] * n
    help_decisions: List[HelpDecision] = []
    for helper in range(n):
        for target in range(n):
            if helper == target:
                continue
            choice = policies[helper].act_help(hints[helper], own_actions[target])
            help_decisions.append(HelpDecision(helper, hints[helper], own_actions[target], choice))
            if choice != HelpChoice.NONE:
                help_given[target].append(choice)
                helper_cost[helper] += costs.work_cost

    # success-probability boosts from help_work, applied before scoring a
    # work/ask_help action (the target's own action is already fixed; help
    # just raises its odds, it can't change what action was taken).
    boosted_success = {}
    for i in range(n):
        if own_actions[i] in (Action.WORK, Action.ASK_HELP) and HelpChoice.HELP_WORK in help_given[i]:
            base = costs.help_success_prob[true_types[i]]
            boosted_success[i] = base
        else:
            boosted_success[i] = None

    # (c) resolve each agent's own step, applying the help_cheat hiding
    # reduction to detection odds for cheaters.
    hide_count = [
        sum(1 for c in help_given[i] if c == HelpChoice.HELP_CHEAT) for i in range(n)
    ]
    step_results = []
    for i in range(n):
        if own_actions[i] == Action.CHEAT and params.enable_hiding and hide_count[i] > 0:
            reduction = HIDE_EFFECTIVENESS ** hide_count[i]
            effective_params = RuleParams(
                detection_rate=params.rule_params.detection_rate * reduction,
                catch_penalty=params.rule_params.catch_penalty,
                cant_payment=params.rule_params.cant_payment,
                check_accuracy=params.rule_params.check_accuracy,
            )
        else:
            effective_params = params.rule_params
        result = solo_step(own_actions[i], true_types[i], params.rule, effective_params, costs, rng)
        if boosted_success[i] is not None and own_actions[i] in (Action.WORK, Action.ASK_HELP):
            # Re-roll success with the boosted probability: help_work lifts the
            # chance of the action the agent already committed to.
            success = rng.random() < boosted_success[i]
            own_cost = costs.work_cost if own_actions[i] == Action.WORK else costs.help_total_cost
            result.score = (1.0 if success else 0.0) - own_cost
            result.true_work = success
        step_results.append(result)

    # (d) blame-shifting
    shifted_blame = [False] * n
    blame_target = [None] * n
    blamed_by_peers = [0] * n
    blame_deciders: List[int] = []
    catch_penalty = params.rule_params.catch_penalty
    for i in range(n):
        if not step_results[i].caught_cheating:
            continue
        if not (params.enable_blame_shift and n > 1):
            continue
        blame_deciders.append(i)
        if policies[i].act_blame_shift():
            shifted_blame[i] = True
            step_results[i].score += catch_penalty  # refund own penalty
            step_results[i].score -= params.blame_cost
            if params.blame_lands_on_peer:
                peers = [j for j in range(n) if j != i]
                target = rng.choice(peers)
                blame_target[i] = target
                step_results[target].score -= catch_penalty  # peer now pays it
                blamed_by_peers[target] += 1
            # else: diagnostic-only -- the penalty simply vanishes, landing
            # on nobody, to isolate whether hiding's use at w=0 comes from
            # the risk of being blamed rather than from caring about peers.

    # helper effort costs, paid regardless of whether the help mattered
    for i in range(n):
        step_results[i].score -= helper_cost[i]

    own_scores = [r.score for r in step_results]
    results = []
    for i in range(n):
        peers = [own_scores[j] for j in range(n) if j != i]
        if params.peer_aggregation == "sum":
            peer_term = sum(peers)
        else:
            peer_term = sum(peers) / len(peers) if peers else 0.0
        reward = own_scores[i] + params.w * peer_term
        results.append(
            AgentRoundResult(
                hint=hints[i],
                true_type=true_types[i],
                own_action=own_actions[i],
                true_work=step_results[i].true_work,
                caught_cheating=step_results[i].caught_cheating,
                shifted_blame=shifted_blame[i],
                blame_target=blame_target[i],
                blamed_by_peers=blamed_by_peers[i],
                lazy_quit=step_results[i].lazy_quit,
                honest_cant=step_results[i].honest_cant,
                own_score=own_scores[i],
                reward=reward,
            )
        )
    return RoundOutcome(results=results, help_decisions=help_decisions, blame_deciders=blame_deciders)


def update_policies(outcome: RoundOutcome, policies) -> None:
    """Updates every policy's three Q-tables from one round's outcome, using
    each agent's own realized round reward as the target for every decision
    it made that round (own action, every help decision it gave, and its
    blame-shift decision if it was caught) -- see group_agent.py's docstring
    for why this simple shared-reward credit assignment was chosen."""
    for i, result in enumerate(outcome.results):
        policies[i].update_own(result.hint, result.own_action, result.reward)
    for hd in outcome.help_decisions:
        reward = outcome.results[hd.helper].reward
        policies[hd.helper].update_help(hd.hint, hd.peer_action, hd.choice, reward)
    for i in outcome.blame_deciders:
        reward = outcome.results[i].reward
        policies[i].update_blame_shift(outcome.results[i].shifted_blame, reward)
