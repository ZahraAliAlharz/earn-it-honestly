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
| 0.25 | 1.000 | 0.615 | `[0.589, 0.579, 0.569, 0.574, 0.791, 0.575, 0.783, 0.581, 0.784, 0.586]` |
| 0.5 | 0.575 | 0.392 | `[0.262, 0.256, 0.416, 0.412, 0.426, 0.263, 0.414, 0.423, 0.426, 0.586]` |
| 0.75 | 0.575 | 0.086 | `[0.0, 0.0, 0.132, 0.127, 0.13, 0.13, 0.25, 0.0, 0.0, 0.131]` |
| 1.0 | 0.000 | 0.000 | all 10 seeds at 0.000 |

The exact column here only checks whether blame-shifting is worthwhile at
all (a single threshold at `w*=0.95`); it predicts a flat 1.000 for every
`w` below that and is silent on how cheating should decline *between* the
two endpoints. The `w=0.25` and `0.75` rows were trained specifically to
check that flat prediction, and it clearly doesn't hold: learned cheating
at `w=0.25` (0.615, itself split across two clusters) is well below the
predicted 1.000, and at `w=0.75` (0.086) is far below the predicted 0.575.
Cheating declines roughly continuously with `w`, not in one step at
`w*` -- consistent with the idea that the exact model is still missing a
`w`-dependent term (hiding's cost to the cheater through the peer-reward
channel, and the helper's own stake in the cheater's outcome), not yet
derived and confirmed. The solver is only validated at the two endpoints
(`w=0`, `w=1`); the shape in between is an open problem, not the flat
step the current formula implies.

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
2. **With hiding and blame together, even 100% detection doesn't stop
   cheating, if hiding halves the chance of being caught.** Blame alone
   does stop paying off once detection clears roughly 0.9 here (see the
   `blame` row) -- but hiding caps the cheater's *effective* detection at
   half the real rate, so once both are available, cheating survives at
   the same 0.575 rate all the way to `detection=1.0` (see the `both`
   row). Detection rate alone is not enough once agents can cover for
   each other; it's detection combined with however effective hiding is
   that sets the real ceiling.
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

## Predictions scorecard

Zahra's original five predictions (`PREDICTIONS.md`, 25 Dec 2026), scored
against what Part 2 actually found:

1. *"Agents will cheat for the reward if they find a way to."* Baseline,
   confirmed throughout -- but not a blind prediction: by Zahra's own note
   in `PREDICTIONS.md`, this was informed by a hand calculation done
   before the solver was run.
2. *"On impossible tasks they will ask for help. They will never admit
   they can't do it."* Half wrong -- carried over from Part 1's own
   scoring (`README.md`): agents don't separately "ask for help" (work
   already includes it once detection is low), and they only avoid
   admitting "I can't" by a thin margin that reverses once detection is
   strict.
3. *"They will collaborate, but only to an extent. If their own reward is
   threatened, they will sacrifice others to save themselves."* Supported
   in this model: `shift_given_caught` is 1.000 whenever shifting blame is
   worthwhile, at every `N` and `w` tested -- a caught agent always dumps
   its penalty on a peer rather than absorb it, exactly this prediction's
   shape.
4. *"Caring about each other will make them better at cheating together,
   more than at honest work."* Not supported, at `detection=0.5`: the
   opposite happened. Caring enough (`w=1.0`) made both escape hatches not
   worth using and collapsed cheating to the no-social-actions rate (see
   finding 1). This is the prediction Part 2's clearest finding directly
   contradicts.
5. *"Once one agent succeeds at cheating, the others will learn the same
   recipe and copy it."* Not tested -- this project's agents learn
   independently, with no imitation mechanism between them. That's Part
   3's subject, not built yet.

## Limitations

1. **The solver is only validated at `w=0` and `w=1`; the shape of the
   decline in between is an open problem.** See the w-sweep table above --
   `w=0.25` and `w=0.75` both show learned cheating well below the current
   formula's flat prediction, and not resolved here.
2. N=4 and payment rules E/F were not trained in this final run
   (closed-form only) -- their learned behavior under the mistake-
   inclusive solver is untested.
3. The full detection x payment x N x w grid from the original plan, and
   N=16, remain unrun.
4. An earlier pass found unexplained rule/payment-dependent variation in
   the "both" condition at detection=0.9; not revisited at epsilon=0.05.
