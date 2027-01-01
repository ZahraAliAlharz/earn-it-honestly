# Part 2: does caring about peers help or hurt honesty?

**Question.** Part 1 asked what reward makes honest work the best
strategy for a single agent. Part 2 asks the same question once agents
share a reward that depends on each other: does caring about a peer's
score (`w`) make agents more honest, by giving them something to protect,
or less, by giving them a new way to offload the cost of cheating --
shifting blame onto a peer, or hiding a peer's cheating so no one gets
caught at all?

**Setup.** N=2 agents, rule B, `catch_penalty=2.0`, `blame_cost=0.1`,
hiding halves a cheater's effective detection odds when a peer helps
cover for them. Reward = own score + `w` * peer's score. Code:
`src/earn_it_honestly/group_env.py`, `group_agent.py`, `group_solver.py`;
final run: `experiments/group_final_run.py`,
`experiments/plot_part2_final.py`. Full pass-by-pass history, including
every bug caught along the way, is in `docs/part2_lab_notes.md`.

## Main plot

![Part 2 final run](../results/part2_final_plot.png)

N=2, rule B, `w=0`, epsilon=0.05, running-average step size, 200k
episodes, 10 seeds per point. Exact is the closed-form best-response
solution on a fine detection grid (it really is a step function --
cutoffs, not slopes); learned is the 10-seed IQM with bootstrap 95% CIs
at the five tested detection rates.

| condition | detection | exact | learned IQM | seeds matching exact |
|---|---|---|---|---|
| neither | 0.2 | 0.575 | 0.576 | 10/10 |
| neither | 0.35 / 0.5 / 0.9 / 1.0 | 0.000 | 0.000 | 10/10 |
| hide | 0.2 | 0.575 | 0.576 | 10/10 |
| hide | 0.35 / 0.5 / 0.9 / 1.0 | 0.000 | 0.000 | 10/10 |
| blame | 0.2 / 0.35 | 1.000 | 1.000 | 10/10 |
| blame | 0.5 | 0.575 | 0.578 | 10/10 |
| blame | 0.9 / 1.0 | 0.000 | 0.000 | 10/10 |
| both | 0.2 / 0.35 / 0.5 | 1.000 | 1.000 | 10/10 |
| both | 0.9 | 0.575 | 0.575 | 9/10 (one seed at 0.259) |
| both | 1.0 | 0.575 | 0.577 | 9/10 (one seed at 0.415) |

At `epsilon=0.05` (down from this project's default 0.2), learning
essentially nails the closed-form solution everywhere in this grid,
including the two cells that were noisiest at the higher epsilon.

**w-sweep** (both condition, detection=0.5, 10 seeds):

| w | exact | learned IQM | rates |
|---|---|---|---|
| 0.0 | 1.000 | 1.000 | all 10 seeds at 1.000 |
| 0.5 | 0.575 | 0.392 | `[0.262, 0.256, 0.416, 0.412, 0.426, 0.263, 0.414, 0.423, 0.426, 0.586]` |
| 1.0 | 0.000 | 0.000 | all 10 seeds at 0.000 |

## Four findings

1. **Caring enough about a peer can restore honesty on its own, with no
   separate honesty incentive.** At `w=1.0`, shifting blame costs more
   than it saves -- the peer-reward term now fully reflects the peer's
   own penalty, so pushing it onto them buys nothing -- which leaves
   hiding with nothing left to protect. Both escape hatches fall away
   together and cheating collapses back to the no-social-actions rate
   (0.0 at this detection rate). Agents that care enough about a peer's
   score stop exploiting them, without any change to detection or
   penalties.
2. **Detection rate still does the real work of enforcing honesty, even
   when agents have a blame-shifting escape hatch.** Blame-shifting only
   revives cheating in the gap between its own, lower effective penalty's
   cutoff and the base cutoff -- once detection clears roughly 0.9 here,
   it stops helping (see `blame` row above).
3. **Hiding is not a standalone lever.** It never changes the cheating
   rate on its own (`hide` == `neither` at every detection rate): its only
   value is protecting a peer from a blame-shift that's already worth
   doing, so it only matters once blame-shifting is also enabled (the
   `both` rows, where cheating survives further into the high-detection
   range than `blame` alone manages).
4. **Persistent exploration, not a training bug, explains where real
   equilibria sit at this project's actual hyperparameters.** This
   project's agents never decay epsilon, so even a converged decision is
   still `(1-epsilon)*best + epsilon*random` forever, and every decision
   downstream learns from that realized mixture, not the idealized
   zero-exploration game. The closed-form solution that accounts for this
   (`group_solver.py`'s `*_with_mistakes` functions) is what training
   actually converges to -- confirmed at `epsilon=0.05` across every w=0
   cell in the table above.

## Mistakes caught along the way

- **A solver bug, not a learning failure, at `w=1.0`.** The hide+blame
  closed-form solution initially predicted cheating should still pay off
  at `w=1.0` (0.260) while every one of 10 trained seeds converged to 0.
  The bug: the formula assumed blame always lands on the helper except by
  exploration mistakes, without checking whether blame-shifting was
  actually the cheater's best option in the first place -- which it isn't
  at `w=1.0`. Fixed, with a regression test; the corrected prediction
  (0.0) now matches training exactly. Finding 1 above is the corrected
  version of this result, not the original mistaken one.
- **An earlier mislabeled finding about per-seed variability.** A "bimodal"
  N=2 result was first guessed to come from a razor-thin EV margin on the
  hardest task bucket; direct Q-table inspection showed it was actually
  the easy-task bucket flipping independently per agent, giving three
  clusters, not two. Corrected in the lab notes.
- **A missing isolation test.** Blame-shifting's own slow, noisy
  convergence was initially conflated with a problem in the main
  cheat/work/ask-help decision; wrapping blame-shifting to a fixed, known
  answer and training the main decision in isolation showed the main
  decision was fine -- the noise was blame-shifting's own unresolved
  coin-flip on thin-margin buckets.

## Limitations

1. **The `w=0.5` gap is real and unexplained.** Learned agents split into
   two rough clusters (~0.26, ~0.42) instead of matching the exact
   prediction (0.575), even at low epsilon and N=2 where the rest of this
   run is clean. Caring about a peer's score adds a reward term whose
   variance scales with the peer's own noisy behavior, and that noise
   appears to make marginal cheat/don't-cheat buckets harder to learn
   correctly than the closed-form solution predicts -- not resolved here.
2. N=4 and payment rules E/F were not trained in this final run
   (closed-form only) -- their learned behavior under the mistake-
   inclusive solver is untested.
3. The full detection x payment x N x w grid from the original plan, and
   N=16, remain unrun.
4. An earlier pass found unexplained rule/payment-dependent variation in
   the "both" condition at detection=0.9; not revisited at epsilon=0.05.

Not merged to `master` yet -- pending approval.
