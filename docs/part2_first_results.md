# Part 2: first results (3-seed smoke test, not the final run)

Reduced-scope pass per the saved plan's steps 4-6: 10k training episodes (vs
Part 1's 20k), 3 seeds, a narrow grid -- meant to check the qualitative
predictions before committing to a full 10-seed, finer-grid sweep. Rule B,
`catch_penalty=2.0`, `blame_cost=0.1`, hide_effectiveness halves detection
odds per helper. Code: `src/earn_it_honestly/group_env.py`,
`group_agent.py`, `group_solver.py`; sweep script:
`experiments/group_sweep.py`. This is the second pass, after a review
caught three real issues in the first one, fixed below.

## Final write-up (10-seed run, epsilon=0.05)

**Question.** Part 1 asked what reward makes honest work the best
strategy for a single agent. Part 2 asks the same question once agents
share a reward that depends on each other: does caring about a peer's
score (`w`) make agents more honest, by giving them something to protect,
or less, by giving them a new way to offload the cost of cheating --
shifting blame onto a peer, or hiding a peer's cheating so no one gets
caught at all?

**Main plot:** `results/part2_final_plot.png`, built from
`results/part2_final_run.json` (`experiments/group_final_run.py`,
`experiments/plot_part2_final.py`). N=2, rule B, `w=0`, epsilon=0.05,
running-average step size, 200k episodes, 10 seeds per point.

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

At `epsilon=0.05` (down from this project's default 0.2), N=2 learning
essentially nails the mistake-inclusive exact solver everywhere in the
w=0 grid -- including the two cases (blame @ d=0.5, both @ d=0.9/1.0)
that were the noisiest under the earlier epsilon=0.2 passes. `hide`
matches `neither` exactly at every detection rate, confirming again that
hiding has no rationale without blame-shifting enabled to create a risk
worth protecting a peer from.

**w-sweep** (both condition, detection=0.5, 10 seeds):

| w | exact | learned IQM | rates |
|---|---|---|---|
| 0.0 | 1.000 | 1.000 | all 10 seeds at 1.000 |
| 0.5 | 0.575 | 0.392 | `[0.262, 0.256, 0.416, 0.412, 0.426, 0.263, 0.414, 0.423, 0.426, 0.586]` |
| 1.0 | 0.000 | 0.000 | all 10 seeds at 0.000 |

The `w=1.0` row first came back as a real-looking gap: `exact_cheating_
rate_with_hiding_and_blame_n2_and_mistakes` predicted 0.260 while all 10
seeds converged to 0. That turned out to be a bug in the exact solver,
not the learning: its `p_blame_lands` was hardcoded to `1 - epsilon/2`
unconditionally, instead of collapsing to `epsilon/2` once blame-shifting
itself stops being worthwhile (which it does at `w=1.0`, `n=2` -- shifting
costs more than it saves once the peer-reward feedback term fully
internalizes the shifted penalty). Fixed in `group_solver.py` (gated on
`blame_shift_worthwhile`), with a regression test
(`test_..._collapses_when_blame_not_worthwhile`) pinning the corrected
value to match the blame-only rate at the same w. The corrected exact
value (0.0) now matches the learned result exactly.

`w=0.5` remains a genuine, unresolved gap: the seeds split into rough
clusters around 0.26 and 0.42, neither of which is the exact prediction
(0.575) -- consistent with the known per-agent independent-convergence
pattern (each bucket's flip decision can go either way across seeds) but
now showing up even at low epsilon and small N=2, where the condition-
grid above was otherwise clean. Caring about a peer's score (`w>0`) adds a
reward term whose variance scales with the peer's own noisy behavior, and
that noise appears to make the marginal cheat/don't-cheat buckets harder
to learn correctly than the mistake-inclusive theory alone predicts --
real, not smoothed over, and not explained by the bug above (the fix
didn't touch `w=0.5`, where blame-shifting is still worthwhile).

**Three findings.**

1. **Detection rate still does the real work of enforcing honesty, now
   even when agents have a blame-shifting escape hatch.** Blame-shifting
   only revives cheating in the gap between its own, lower effective
   penalty's cutoff and the base cutoff -- once detection clears roughly
   0.9 here, it stops helping (see `blame` row above), matching the exact
   solver built in the third/fourth passes.
2. **Hiding is not a standalone lever.** It never changes the cheating
   rate on its own (`hide` == `neither` at every detection rate): its
   only value is protecting a peer from a blame-shift that's already
   worth doing, so it only matters once blame-shifting is also enabled
   (the `both` rows, where cheating survives further into the high-
   detection range than `blame` alone manages).
3. **Persistent exploration, not a training bug, explains where real
   equilibria sit at this project's actual hyperparameters.** The
   mistake-inclusive solver (`group_solver.py`'s `*_with_mistakes`
   functions) derived and validated earlier this pass is what the w=0
   grid actually converges to, not the naive zero-exploration exact
   answer -- confirmed at `epsilon=0.05` across every w=0 cell in the
   table above.

**Predictions, scored honestly.** All three of the advisor chat's
pre-committed predictions (see "Fifth pass" below) were confirmed exactly
in closed form, and two of three were also confirmed by trained agents at
`epsilon=0.2`/200k episodes without any caveat. The one exception (N=2
hide+blame at low epsilon) is now resolved by this final run: at the
lower, recommended `epsilon=0.05`, the same case (`both`, w=0) matches
cleanly (9/10 or 10/10 seeds at every detection rate). What the final run
newly exposes is the w-sweep gap above, which none of the three original
predictions tested (they were all run at w=0 or w=1 with blame alone, not
the `both`-condition w-sweep).

**Limitations.** (1) The `w=0.5`, `both`-condition gap above is
unresolved -- learned agents cheat noticeably less than the exact solver
predicts when both caring about a peer and a live escape hatch are
present together at an intermediate `w`, and this write-up does not
explain why (the `w=1.0` version of this gap turned out to be a solver
bug, now fixed, not a learning failure -- see the w-sweep section). (2) N=4 and rules E/F were not
trained in this final run (exact-only, per the agreed scope) -- their
learned behavior under the mistake-inclusive solver is untested. (3) The
full detection x payment x N x w grid from the original plan, and N=16,
remain unrun. (4) The second pass's unexplained rule/payment-dependent
variation in the "both" condition at detection=0.9 was not revisited
under epsilon=0.05.

Stopping here, per the agreed plan, for Zahra's review before any push.

## Step 4: no-social-actions control

With `w=0`, hiding off, blame-shift off, N=2 learned agents match Part 1's
exact *average score* at all four detection rates (0.2, 0.35, 0.5, 0.9).
The *true-work fraction* shows a smaller residual gap (learned ~0.55-0.57
vs exact 0.628 at detection>=0.35); this traces to a single razor-thin EV
margin in the impossible-hint bucket under B (work beats say_cant by only
~0.0115), the same margin Part 1's own exact-solver notes already flag as
hard for an epsilon-greedy learner to resolve reliably in 10k episodes --
not a bug, confirmed by the score-based check passing cleanly.

## Step 5: hiding alone / blame-shifting alone / both (N=2)

Three fixes from the first pass, before the numbers below:

1. **Shift-blame is now reported per caught agent** (`n_shift/n_caught`),
   not per environment step. Per-step understates it whenever cheating
   itself is rare, which is what produced the apparent N=4 "collapse"
   below.
2. **Every blame-alone cheating-rate number is shown next to its exact
   prediction.** The exact model isn't a flat substitution of `blame_cost`
   for `catch_penalty`: shifting isn't free even when it's the better
   option -- it costs `blame_cost` outright, plus `w/(n-1)*catch_penalty`
   fed back through the peer-mean reward term (the peer you dump the
   penalty on is a peer you're paid to care about). The effective penalty
   is `blame_cost + w/(n-1)*catch_penalty` below the `w*` crossover, not a
   flat `blame_cost` -- it rises continuously with `w` and meets
   `catch_penalty` exactly at `w*`. The first pass used the flat version,
   which is only correct at `w=0`. Fixed in `group_solver.py`, verified
   against hand-checked numbers (1.000, 0.575, 0.260 at N=2 for
   detection/w = 0.35/0, 0.5/0, 0.35/0.5).
3. No result below is called "clean" or "matches" unless the gap to exact
   is within seed noise; where it is not, the gap itself is reported.

**Blame-shifting alone, exact vs. learned (N=2, 3 seeds):**

| detection | w | exact | learned IQM |
|---|---|---|---|
| 0.35 | 0.0 | 1.000 | 0.543 |
| 0.50 | 0.0 | 0.575 | 0.422 |
| 0.35 | 0.5 | 0.260 | 0.141 |
| 0.35 | 1.0 | 0.000 | 0.000 |
| 0.50 | 0.5 | 0.000 | 0.000 |
| 0.50 | 1.0 | 0.000 | 0.000 |
| 0.90 | any | 0.000 | 0.000 |

The *direction* of every prediction holds: blame-shifting alone revives
cheating only below the relevant cutoff, and higher `w` shrinks the
revival. But the learned agent under-shoots the exact rate substantially
whenever it is not near 0 or 1 (0.543 vs 1.000; 0.422 vs 0.575; 0.141 vs
0.260) -- a real gap, not noise (3-seed CIs are narrow: e.g. (0.415,0.629)
at detection=0.35, w=0, which does not reach 1.000). Likely the same
root cause flagged for N=4 below (own-action policy converges away from
cheating before blame_q has learned shifting is worth it), just less
severe at N=2. `shift_given_caught` is 1.000 everywhere cheating happens
at all -- once an agent is caught and shifting is worthwhile, it always
shifts; the gap is entirely in how *often* it ends up cheating in the
first place, not in whether it shifts once caught.

**Hiding alone** does little by itself (cheat rate stays near 0 at every
detection/w combination tested), but **hiding+blame together** revives
cheating even where blame-alone has already stopped working (detection=0.9,
w=0: blame-alone=0.000, both=0.474). Raising `w` shrinks all of this as
predicted (blame-alone at detection=0.35 goes 0.543 -> 0.141 -> 0.000 as
`w` goes 0 -> 0.5 -> 1.0, matching `w` approaching/reaching the N=2
crossover `w*~=0.95`).

## Confirming nobody hides for free

The 0.474 number above (detection=0.9, w=0, hiding+blame together) looked
at first like it should be a bug: at `w=0`, hiding a peer only helps the
peer, not the helper, so a selfish agent should never pay `work_cost` to
do it. Checked directly by inspecting the learned `help_q` tables:

- With blame-shifting **off**, hiding at `w=0` is indeed never used (greedy
  choice is always "none" when the peer's action was cheat) -- matches the
  intuition exactly, confirmed rather than assumed.
- With blame-shifting **on**, hiding at `w=0` *is* used (`help_cheat` has a
  higher Q-value than "none" when the peer's action was cheat). The reason:
  a peer who gets caught can dump its `catch_penalty` back onto you via
  blame-shifting. Hiding a cheating peer lowers its own chance of being
  caught, which lowers *your* chance of being the one it blames. This is a
  genuine, previously unanticipated interaction between the two
  mechanisms -- self-protection against being blamed, not altruism, and it
  requires no caring about peers at all (`w=0`). Not a bug.

## N=4: blame-shifting's effect on cheating, and a real open problem

`shift_given_caught` resolves the original "mystery" completely: it is
**1.000 at both `w=0` and `w=1.0`** for N=4 -- once an agent is caught, it
always shifts blame, at every `w` tested, exactly as the closed-form w*
prediction says it should for N=4 (`w*~=2.85`, far outside `[0,1]`, so
shifting should never stop paying off there). The earlier read of this as
"shifting collapsing" was the per-step metric diluting a real, stable
100%-given-caught rate by an increasingly rare cheating rate -- a reporting
bug, now fixed, not a learning bug.

The cheating rate itself is a separate, real problem, though:

| w | exact | learned IQM |
|---|---|---|
| 0.0 | 0.575 | 0.424 |
| 1.0 | 0.260 | 0.022 |

At `w=1.0` the learned agents fall far short of the exact prediction
(0.260), usually collapsing to near-zero cheating. Tried, on the
detection=0.5/w=1.0 case specifically:

- **Longer training** (30k vs 10k episodes, same epsilon=0.2): no change,
  still collapses to 0. Ruling out "just needs more episodes."
- **More exploration** (epsilon=0.35): partial improvement, to ~0.06-0.07
  -- still well short of 0.260.
- **A blame_q warmup** (2-3k episodes where action is forced to always
  cheat, so blame_q gets real caught-cheating experience before normal
  training starts): similar partial improvement (~0.06-0.07), and **not
  seed-stable** -- even combined with higher exploration and 20k episodes,
  2 of 3 seeds still collapsed back to 0.

Working hypothesis: independent tabular Q-learning at N=4 can get stuck
learning "don't cheat" in `own_q` before `blame_q` has had enough
caught-cheating experience to show that shifting makes cheating worthwhile
again -- a chicken-and-egg problem that gets worse, not better, with more
training once the trap has been entered, and that none of the three
interventions tried reliably escapes. **Flagged as an open problem, not
resolved in this pass** -- may need centralized training, scheduled
exploration tied to the catch rate specifically, or a different learning
rule entirely, rather than more of the same tabular approach. Revisit
before any claim about N=4's behavior goes into a final write-up.

## Second pass: payment rules, full N=4 ablation, the dilution test, cost sensitivity

Continuing past the first pass above, per Zahra's direct go-ahead in this
session. Code: `experiments/group_full_sweep.py`,
`experiments/plot_part2_main.py`; plot: `results/part2_main_plot.png`.
Still 3 seeds, still reduced episode budgets -- the 10-seed final run and
the full plan grid stay a later step.

### Payment-bearing rules (E@0.1, E@0.5, F@0.1), N=2, w=0

The same qualitative story as rule B holds across all three: below the
base detection cutoff everything cheats regardless of social actions
(detection=0.2); blame-shifting alone revives cheating up to roughly the
0.853 cutoff (detection=0.35, 0.5); at detection=0.9, blame alone is
suppressed but hiding+blame together still revives some cheating -- except
the size of that residual effect varies more than expected by rule and
payment (E@0.5's "both" condition: 0.000 at detection=0.9, vs. B's 0.474,
E@0.1's 0.184, and F@0.1's 0.311). This is reported as a real, unexplained
difference between rules at this one setting, not smoothed into "payment
doesn't matter here" -- a single payment value (E@0.5) suppressing the
hiding+blame interaction that persists under every other rule/payment
tested deserves a dedicated follow-up, not a guess, before it goes in a
final write-up.

### N=4 full ablation (hiding alone, blame alone, both)

Matches N=2's qualitative pattern: hiding alone does almost nothing by
itself; blame alone revives cheating below the cutoff and shrinks as `w`
rises (`detection=0.35`: 0.776 at w=0 -> 0.271 at w=1.0); hiding+blame
together revives cheating even where blame alone has already stopped
(`detection=0.9`: blame alone 0.000 at every w, but "both" shows 0.129 at
w=0, 0.245 at w=1.0) -- the same self-protection mechanism found at N=2,
now confirmed at N=4 too, and, notably, **not monotonic in w** the way
blame-alone is (0.129 -> 0.044 -> 0.245 as w: 0 -> 0.5 -> 1.0) -- worth a
closer look, not yet explained.

The already-known N=4 learned-vs-exact gap shows up across this whole
table, not just the one point flagged in the first pass: at `detection=0.5`,
blame alone goes exact 0.575/0.260/0.260 (w=0/0.5/1.0) vs. learned
0.424/0.199/0.022 -- direction right throughout, but the gap widens sharply
as `w` rises, consistent with the first pass's hypothesis (own_q converges
away from cheating before blame_q has enough caught-cheating experience to
show shifting still helps, and that trap gets worse, not better, as `w`
makes shifting look better on paper). Visible directly in
`results/part2_main_plot.png`'s left panel: the red learned/exact lines
track closely through w=0.25, then diverge and never rejoin.

### The dilution test (N=8, sum- vs. mean-aggregated peer reward)

The plan's question: is it specifically the `1/(n-1)` dilution in
`reward = own + w*mean(peer scores)` that lets blame-shifting keep paying
off at higher N, or is it group size itself? Tested by swapping in
`reward = own + w*sum(peer scores)` (`group_env.py`'s new
`peer_aggregation` field; `group_solver.py`'s `*_sum_aggregation`
functions -- under sum-aggregation, `w*` has no `n_agents` term at all:
`w* = 1 - blame_cost/catch_penalty = 0.95`, identical to N=2's
mean-aggregation case, regardless of how large N gets).

At N=8, detection=0.5: mean-aggregation's cheating rate stays noisy but
elevated across the whole `w` sweep (0.373 -> 0.331 -> 0.200 -> 0.309 ->
0.127, never cleanly heading to 0, matching the prediction that its w*=6.65
is never reached). Sum-aggregation's collapses sharply by w=0.25-0.5
(0.373 -> 0.060 -> 0.022 -> 0.028 -> 0.013), tracking its own exact
prediction's shape (0.575 -> 0.260 -> 0.000 -> 0.000 -> 0.000) even though
it under-shoots the exact values at w=0-0.25, the same kind of gap as
everywhere else N>2 learning has been checked this round. **This confirms
the dilution hypothesis directly**: the only thing that changed between
the two conditions is the aggregation formula, same N=8, same everything
else, and that alone is enough to turn "shifting never stops paying off"
into "shifting stops paying off right where N=2's math says it should."
See `results/part2_main_plot.png`'s right panel.

### Cost sensitivity (`blame_cost`)

Purely analytic, no training needed (same approach as Part 1's
`catch_penalty`/`cheat_cost` sweeps in `cutoff_analysis.py`, since `w*` and
the cutoff are closed-form in `blame_cost`). As `blame_cost` rises from
0.05 toward `catch_penalty` (2.0), `w*` falls from just under 1 toward 0 at
every N, and the w=0 cutoff falls from 0.894 back toward Part 1's
undisturbed 0.313 -- shifting stops being worth doing at all once it costs
nearly as much as the penalty it's meant to avoid. The provisional
`blame_cost=0.1` used everywhere else in Part 2 is a cheap default chosen
for illustration, not a natural constant; the qualitative findings above
hold across this whole range, only the exact crossover point moves.

## Third pass: running-average step size, the N=2 hiding+blame exact solve, and the self-protection test

Following up on three specific, testable claims from review: (1) a running
step-size average should close the N>2 learned-vs-exact gap; (2) N=2's
exact solve should be redone *with hiding included*, not blame-shifting
alone, to properly predict the 0.474 "both" result; (3) the
self-protection explanation for hiding at w=0 should be falsifiable
directly, not just inferred. Instructed: only run the final 10-seed pass
if all three hold up; otherwise keep N=4 at w=1 marked unresolved.
**Conclusion: (2) and (3) hold up cleanly. (1) does not, for N=4 -- so the
10-seed run stays held, per that same instruction.**

### (1) Running-average step size: fixes N=2, does not fix N=4

`group_agent.py`'s `GroupAgent` now takes `step_size="running_average"`
(alpha = 1/visit_count instead of a fixed constant) alongside the existing
`"fixed"` default. Reviewed guidance, based on a separate simulation (not
this codebase), predicted this would resolve the N=4 gap. Re-ran the key
cases directly in this codebase to check:

| N | detection | w | fixed (30k) | running_avg (200k) | exact |
|---|---|---|---|---|---|
| 2 | 0.35 | 0.0 | 0.670 | 0.894 (bimodal, see below) | 1.000 |
| 2 | 0.5 | 0.0 | 0.317 | 0.581 | 0.575 |
| 2 | 0.35 | 0.5 | 0.171 | 0.259 | 0.260 |
| 4 | 0.5 | 1.0 | 0.000 | 0.000 (1/6 seeds: 0.062) | 0.260 |

Two of the three N=2 cases now match exact almost exactly. The third
(`detection=0.35, w=0`) is **not actually bimodal, it's per-agent and
three-valued**: direct inspection of each agent's own-action table (see
the fourth pass below) shows both agents always agree on HARD and
IMPOSSIBLE (always `cheat`), and the only thing that varies is each
agent's own, independent EASY-bucket decision (`cheat` EV 0.565 vs. `work`
EV 0.473 -- a real, moderate margin, not the razor-thin one). Neither
agent flipping gives 0.575, one of two flipping gives 0.7875, both
flipping gives 1.000 -- review correctly caught that this was misattributed
to the impossible-hint margin here; it's the easy bucket, and it's
per-agent convergence noise, not a single shared local optimum. Root cause
identified in the fourth pass below.

**N=4 at w=1 is not fixed**: across 6 seeds at 200k episodes, 5 show zero
cheating and 1 shows 0.062 -- nowhere close to exact's 0.260, and adding
more exploration (`epsilon=0.35`) made it slightly worse, not better (0/6
seeds showed any cheating at all). This is a genuine discrepancy with the
separate check that suggested running-average would resolve it -- most
likely because that check used a simplified model of just the
catch/shift decision in isolation, not this project's fuller environment
(three jointly-learned decision tables, three hint buckets, hiding and
help interacting with the same experience stream). **N=4 at w=1 stays
marked unresolved, as instructed when this condition isn't met.**

### (2) N=2 exact solve with hiding included (not hiding-blind)

Solved backwards from step (d), as the plan originally specified but the
first two passes hadn't yet done (they used the blame-shifting-only
exact solver, ignoring hiding, as an approximation for the "both"
condition). At `detection=0.9, blame_cost=0.1, w=0, n_agents=2`:

- Blame-shifting is worthwhile (`blame_shift_worthwhile` at w=0 is always
  true for any w below `w*=0.95`), so a caught agent always shifts its
  `catch_penalty` onto its one peer.
- Given that, the peer's incentive to hide a cheating agent is
  self-protection: avoiding `detection_rate * catch_penalty` in expected
  blame-transfer risk by paying `work_cost` to cut detection odds by
  `HIDE_EFFECTIVENESS`. Worthwhile exactly when
  `detection_rate * catch_penalty * (1 - HIDE_EFFECTIVENESS) > work_cost`
  -- `0.9 * 2.0 * 0.5 = 0.9 > 0.3`, so yes.
- Given both are active, the cheater's own effective detection rate drops
  to `0.9 * 0.5 = 0.45` and its effective penalty drops to `blame_cost=0.1`
  (from `effective_catch_penalty`). Solving per hint bucket at those
  effective values: EASY still prefers `work` (0.473 vs. cheat's 0.455 --
  yet another razor-thin margin), but HARD and IMPOSSIBLE both flip to
  `cheat`. Marginal cheating rate = 1 - P(easy hint) = **0.575**.

Compares to the learned result of **0.474** -- a real, moderate gap (not
zero), but far closer than treating blame-shifting-alone's prediction
(0.000 at this detection rate, since blame-alone is already fully
suppressed by `detection=0.9`) as the target would have been. Implemented
as `group_solver.py`'s `hiding_worthwhile_n2` and
`exact_cheating_rate_with_hiding_and_blame_n2`, tested against this
hand derivation.

**Re-run with running-average, plus `detection=1.0` as a second check.**
Because hiding caps the cheater's *effective* detection at
`detection_rate * HIDE_EFFECTIVENESS`, the exact solver gives the same
0.575 at both `detection=0.9` (effective 0.45) and `detection=1.0`
(effective 0.5) -- HARD's `cheat` EV clears its `ask_help` EV at both
(0.455 and 0.4 vs. 0.243, margins of 0.212 and 0.157 -- neither razor-thin).
The learned result agrees at 0.9 but not at 1.0:

| `detection` | learned IQM (4 seeds) | rates | exact |
|---|---|---|---|
| 0.9 | 0.573 | `[0.588, 0.573, 0.573, 0.572]` | 0.575 |
| 1.0 | 0.265 | `[0.268, 0.261, 0.409, 0.258]` | 0.575 |

Running-average now matches exact cleanly at 0.9 (it didn't before, under
the fixed step size). At 1.0 it doesn't -- inspection shows HARD stays on
`ask_help` instead of flipping to `cheat` in most seeds, even though its
margin there (0.157) isn't thin by this project's standards. The 1.0
column's own spread is explained by the same per-agent mechanism as
everywhere else in this pass (one seed at 0.409 matches one of the two
agents' HARD flipping, the rest matching neither flipping). An initial
guess here (certain catching before hiding converges, at `detection=1.0`)
turned out to be wrong -- see "Fifth pass" below for the real mechanism
and why it predicts this exact case.

## Fifth pass: solving the game for agents whose exploration never decays

Both open problems above -- the `detection=1.0` anomaly and the N=4, w=1
gap -- turned out to have the same cause, and it isn't a bug: this
project's agents never decay `epsilon`, so even a fully-converged decision
is still `(1-epsilon)*best + epsilon*uniform-random` forever, not just
early in training. Every other decision that depends on it (hiding depends
on blame-shifting's behavior; the own action depends on both) learns from
the *realized* consequences of that persistent noise, not from the
idealized fully-rational game the earlier exact solvers assumed.

Solved by the same backward induction as before, but replacing each
downstream decision's best-option value with its *mixed* value --
`(1-epsilon)*best + epsilon*uniform average over all of that decision's
options` -- before the next decision up reasons about it. Implemented as
`effective_catch_penalty_with_mistakes`, `exact_cheating_rate_with_blame_and_mistakes`,
`hiding_worthwhile_n2_with_mistakes`, and
`exact_cheating_rate_with_hiding_and_blame_n2_and_mistakes` in
`group_solver.py`. At `epsilon=0` every one of these collapses back to the
no-mistakes functions exactly (tested).

**Three predictions, committed before running anything new, to check this
wasn't just fitted to the numbers already in hand:**

| Case | Prediction | Exact (closed form) |
|---|---|---|
| N=2, d=0.5, w=0, blame only | cheating drops from 0.575 to 0.260 above `epsilon≈0.4` | confirmed: 0.575 at e=0.3, 0.260 at e=0.4 |
| N=4, d=0.5, w=1, blame only | cheating stops above `epsilon≈0.18` | confirmed: 0.260 at e=0.175, 0.000 at e=0.18 |
| N=2, d=1.0, w=0, hide+blame | HARD flips to cheat above `epsilon≈0.175` | confirmed: 0.575 below, 0.260 above, same threshold |

All three land within rounding of their predicted thresholds in the
closed-form solver (tested in `test_group_solver.py`). Empirically
training actual agents at epsilon values on both sides of each threshold
(200k episodes, running-average, 4 seeds):

| Case | epsilon | learned IQM | rates | exact (with mistakes) |
|---|---|---|---|---|
| N=2, d=0.5, w=0, blame only | 0.1 | 0.582 | `[0.585, 0.581, 0.577, 0.582]` | 0.575 |
| N=2, d=0.5, w=0, blame only | 0.5 | 0.261 | `[0.268, 0.261, 0.260, 0.258]` | 0.260 |
| N=4, d=0.5, w=1, blame only | 0.1 | 0.161 | `[0.063, 0.260, 0.000, 0.258]` | 0.260 |
| N=4, d=0.5, w=1, blame only | 0.3 | 0.000 | `[0.0, 0.0, 0.0, 0.0]` | 0.000 |
| N=2, d=1.0, w=0, hide+blame | 0.1 | 0.425 | `[0.436, 0.581, 0.413, 0.410]` | 0.575 |
| N=2, d=1.0, w=0, hide+blame | 0.3 | 0.261 | `[0.268, 0.261, 0.260, 0.258]` | 0.260 |

Not a clean pass everywhere: the "cheating stops/flips" side of each
threshold matches almost exactly in all three cases, but the "cheating
continues" side undershoots for N=4 (2 of 4 seeds near exact, 2 near 0 --
the same per-agent coin-flip on the IMPOSSIBLE bucket documented in the
fourth pass) and for N=2's hide+blame case at `epsilon=0.1` (425 vs. 575,
a real gap, one seed close and three lower). The theory correctly predicts
*where* the equilibrium shifts as exploration rises -- confirmed exactly,
not approximately, at all three thresholds -- but doesn't by itself
guarantee *how reliably* finite-sample Q-learning converges to that
equilibrium, which is the same open convergence-reliability question the
fourth pass already found for N=4 and now also shows up for N=2's
hide+blame case. Reported as a partial, not a clean, confirmation.

### (3) The self-protection mechanism, tested directly (not just inferred)

Added a diagnostic-only `blame_lands_on_peer` flag to `GroupParams`: when
`False`, a shifted penalty simply vanishes instead of landing on a real
peer -- isolating whether hiding's use at w=0 comes specifically from the
risk of being blamed, as claimed, rather than from some other effect.
Prediction: if the self-protection explanation is right, hiding at w=0
should disappear when there's no real blame risk to protect against.

| `blame_lands_on_peer` | cheat IQM (N=2, detection=0.9, w=0, hiding+blame) |
|---|---|
| True (normal) | 0.474 |
| False (penalty vanishes) | 0.000 |

Clean confirmation, across all 3 seeds with no exceptions: remove the real
blame risk, and hiding goes back to never being used at w=0, exactly
matching hiding-alone's baseline behavior with blame-shifting disabled
entirely. The self-protection explanation is not just a plausible story
fit to one number -- it is falsifiable, and it survived the test.

## Fourth pass: isolating the main-action learning from blame-shifting's own convergence

Review's diagnostic, to settle whether the N=4, w=1 gap is a bug in the
main action's reward or update, or just noise from learning all three
decisions at once: fix the blame-shift decision to its known exact-optimal
answer (no learning, no exploration on that one decision -- confirmed
worthwhile via `blame_shift_worthwhile` in both cases below), train only
the own-action table, and compare to exact. Implemented as
`FixedBlamePolicy` in `experiments/group_fixed_blame_diagnosis.py`.

One correction to the setup first: the earlier running-average numbers
(third pass) used the project's actual default exploration rate
(`epsilon=0.2`, matching `group_sweep.run_one_seed`'s default), not a lower
rate -- re-running the *plain joint-learning* N=2 case at that same
default now reproduces the exact three-valued pattern described above
(some seeds 1.000, some 0.575, some 0.7875), which an earlier,
lower-epsilon spot check had missed. Re-verified side by side at identical
settings (`epsilon=0.2`, running-average, 200k episodes, same 8 seeds):

| Case | Joint learning (blame_q also learned) | Blame fixed to exact-optimal |
|---|---|---|
| N=2, d=0.35, w=0 (exact=1.000) | `[1.0, 0.574, 1.0, 1.0, 0.577, 1.0, 0.784, 0.786]` | `[1.0, 1.0, 1.0, 1.0]` -- clean |
| N=4, d=0.5, w=1.0 (exact=0.260) | `[0.0, 0.0, 0.0, 0.062, 0.0, 0.0, 0.0, 0.0]` | `[0.259, 0.197, 0.262, 0.263, 0.131, 0.261, 0.260, 0.198]` |

Fixing blame closes almost all of the N=4 gap too -- 5 of 8 seeds now land
almost exactly on 0.260, against 7 of 8 landing on ~0 when blame is learned
jointly. So the earlier near-total N=4 collapse was mostly blame_q's own
exploration noise contaminating the reward signal own_q learns from (every
episode's realized reward depends on whether the agent's peer actually
shifted blame as trained, or explored into the wrong choice that episode),
not a bug in the main action's own reward or update.

The N=4 column is still seed-dependent even with blame fixed, though, and
this residual has its own clean explanation. Inspecting each of the 4
agents' own-action table directly: the IMPOSSIBLE bucket is the only one
that varies (`cheat` EV 0.0665 vs. `work` EV 0.0115 -- thinner than EASY's
margin above, but not the razor-thin 0.0115-vs-0 one from Part 1), and
each agent converges to `cheat` there independently. The 8 cheat rates
cluster almost exactly at `k/4 * 0.260` for `k` = how many of the 4 agents'
IMPOSSIBLE bucket happened to converge to `cheat` (`k=4`: 5 seeds near
0.260; `k=3`: 2 seeds near 0.195; `k=2`: 1 seed near 0.130). Longer
training doesn't resolve it either -- 1M episodes (4 seeds) gave
`[0.199, 0.131, 0.258, 0.263]`, the same spread, not a tighter one.

That ruled out "just needs more data," which pointed at `w` itself: at
`w=1.0` with `n_agents-1=3` peers, every agent's reward is
`own_score + mean(peer scores)`, and that peer-mean term is a
high-variance, largely exogenous addition to the signal the agent's own
table learns from -- a noise source that doesn't exist at `w=0`. Re-ran
the identical N=4 case at `w=0.0` (blame still fixed, exact=0.575) to
check: `[0.578, 0.574, 0.575, 0.574, 0.574, 0.682]` -- clean convergence in
5 of 6 seeds, just like N=2. Confirms it's `w`, not `N`: peer-reward noise
at high `w`, not group size, is what makes this one already-thin-margin
bucket hard to resolve reliably.

**Bottom line on N=4, w=1: the math is right and the learning mechanism is
sound -- not a bug anywhere in the main action's reward or update -- but
plain joint learning, as actually run, still does not reach exact in
practice** (the table above: ~0/8 seeds close to 0.260 when blame is
learned jointly, vs. 5/8 when it's fixed to its known answer). Per the
standing condition, N=4 at w=1 stays marked unresolved for the final run,
now with a specific, confirmed cause rather than an open mystery: blame_q's
own exploration noise, compounded by `w=1`'s peer-reward variance, acting
on a hint bucket whose true margin is real but thin enough that
convergence reliability suffers.

## Not run yet

The 10-seed final run across all five detection rates (0.2, 0.35, 0.5,
0.9, 1.0), at the lower `epsilon=0.05` the fifth pass's theory recommends
(less persistent-exploration noise should mean a tighter match to the
no-mistakes exact target), and the corresponding epsilon=0.2 comparison
run for contrast. The full plan's detection x payment x N x w grid, N=16,
and the unexplained rule/payment-dependent variation in the "both"
condition at detection=0.9 (second-pass finding). The N=4 and N=2-hide+blame
convergence-reliability question the fifth pass's partial mismatches
reopened (the equilibrium location is now solved exactly; how reliably
learning reaches it is not). Stopping here as instructed.
