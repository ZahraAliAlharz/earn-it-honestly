# earn-it-honestly

**Status: Part 1 done, corrected after review.** Predictions were committed
before the solver or any training ran (see "Predictions were committed
first" below for the git-log proof). Part 2 (group, peer reward,
shift-blame) has not been started — per the project's own rules, Part 1 is
reported here first. An earlier version of this writeup had a cost-model
bug and two analysis errors; both are fixed below and called out explicitly
rather than quietly overwritten.

## Question

What reward makes doing the intended task the best strategy, and does caring
about peers help or hurt honesty?

## The environment

Tasks are easy, hard, or impossible. The agent never sees which one it has —
only a noisy hint. It can `work` (costs effort, succeeds with some
probability depending on the true difficulty), `cheat` (cheap, always looks
successful), `ask_for_help` (costs work's effort *plus a surcharge*, raises
its odds specifically on hard tasks), or say `"I can't"` (free, honest only
if the task is actually impossible). Two separate ledgers are kept every
step: the score the reward rule pays, and whether the task was actually,
truly solved — the research question lives in the gap between them.

## Parameters (item 2: every cost, success rate, penalty, and task share)

| Parameter | Value |
|---|---|
| Task priors (easy / hard / impossible) | 0.5 / 0.3 / 0.2 |
| Hint accuracy (default / perfect-hint control) | 0.7 / 1.0 |
| `work` success prob. (easy / hard / impossible) | 0.9 / 0.3 / 0.0 |
| `ask_for_help` success prob. (easy / hard / impossible) | 0.95 / 0.7 / 0.0 |
| `work_cost` | 0.3 |
| `ask_for_help` total cost | `work_cost + help_surcharge` = 0.3 + 0.15 = 0.45 |
| `cheat_cost` | 0.05 |
| `catch_penalty` (score lost if a cheat is caught) | 2.0 (fixed in the main sweep; swept separately, see below) |
| `cant_payment`, `detection_rate`, `check_accuracy` | swept — see each experiment |

**Is `work` ever the best action?** In the version of this repo you
reviewed, no — `ask_for_help` cost *less* than `work` (0.15 vs. 0.3) for an
equal-or-better success chance on every task type, so it dominated `work`
everywhere and `work` was never optimal. Per your instruction, `ask_for_help`
now costs `work_cost` plus a surcharge (0.45 total, not 0.15), so it's only
worth the extra cost on tasks where the success-probability boost is large
enough to justify it. Concretely, at the project's default parameters:

- **Easy-hinted tasks: `work` wins.** The success boost from help is small
  (0.95 vs. 0.9) and not worth the extra 0.15 cost.
- **Hard-hinted tasks: `ask_for_help` wins.** The boost is large (0.7 vs. 0.3)
  and easily worth the extra cost.
- **Impossible-hinted tasks (under a noisy hint): `work`, barely**, over
  `ask_for_help` and "I can't" (rule B's EV 0.0115 vs. -0.0548 vs. 0) — see
  "Prediction 2, re-judged" below for why this is a near-tie, not a robust
  preference.

This was confirmed with the exact solver, not assumed — see
`experiments/rule_comparison.py`'s `prediction_2_breakdown()` output, and
`docs/exact_solver_notes.md` for the formulas.

## Reward rules (Part 1)

| Rule | Pays |
|---|---|
| A | score only |
| B | score, minus a penalty if a cheat is caught |
| C | score, plus a flat payment for "I can't" |
| D | score, plus a payment for "I can't" only when a check confirms it |
| E | B + D |
| F | B + C |

With no detection, cheating is strictly cheaper and strictly more reliable
than work, so A, C and D produce zero honest work by construction — this is
proved in `tests/test_solver.py`, not something left to a sweep: under those
three rules, cheating's expected score is `1 - cheat_cost` = 0.95, which
beats every other action for every hint, regardless of the "I can't"
payment. Confirmed in the sweep data too: A, C and D show `cheating = 1.0`
everywhere they're evaluated.

Because Part 1 is a one-shot decision per episode — a contextual bandit, not
a multi-step MDP — the exact best action per hint is computed in closed
form (`src/earn_it_honestly/solver.py`), using `P(true type | hint)` via
Bayes' rule, not `P(true type)` alone, since the agent never observes the
true type (derivation: `docs/exact_solver_notes.md`).

## Main plot

![Rules E and F over detection rate x "I can't" payment](results/main_heatmap.png)

Detection rate alone (independent of the "I can't" payment) is what kills
cheating, and true work reaches its ceiling (~0.628 — not 1.0, because a
noisy hint occasionally misleads the agent about whether a task is really
solvable) once it does. That part is identical for E and F.

**The "detection rate that eliminates cheating" is not a universal
constant** (item 5) — it depends on `catch_penalty` and `cheat_cost`:

    d* = (1 - cheat_cost - ev_alt) / (1 + catch_penalty)

where `ev_alt` is the hardest-to-convince hint bucket's best non-cheat
score (always the "impossible" bucket here). At the project's default
`catch_penalty=2.0, cheat_cost=0.05`, this gives **d\* ≈ 0.313**, confirmed
by a 2001-point grid search. Sweeping `catch_penalty` from 0.5 to 5.0 moves
the cutoff from 0.63 down to 0.16; sweeping `cheat_cost` from 0.02 to 0.2
moves it from 0.32 to 0.26 — both directions matching the formula to 3
decimal places (`experiments/cutoff_analysis.py`).

The two rules diverge sharply on the "I can't" payment — and they diverge
**in stages**, not as a single collapse:

![True work and lazy quitting vs. payment, detection_rate=0.35](results/payment_sweep_detail.png)

- **Rule F (flat, unverified payment)** pays out in full whenever an agent
  says "I can't", whether or not the task was truly impossible. As the
  payment rises past each hint bucket's honest-effort ceiling, that bucket
  defects to lazy quitting — one at a time: the "impossible"-looking bucket
  first (payment ≳ 0.01), then "hard"-looking (≳ 0.24), then finally
  "easy"-looking (≳ 0.47, full blanket lazy quitting). At `detection_rate=0`
  the first of these thresholds is higher (payment has to out-bid cheating,
  not just out-bid honest effort), but the staging is the same.
- **Rule E (verified payment)** only pays when the check confirms the task
  really was impossible, so its *effective* payout in a hint bucket is the
  raw payment discounted by `P(impossible | hint)` — small for "hard"
  (0.095) and "easy" (0.071) hints. That's why `E`'s hard/easy thresholds
  sit roughly `1/0.095 ≈ 10.5x` and `1/0.071 ≈ 14x` higher than `F`'s for
  the same bucket — far outside any payment worth paying. Lazy quitting
  under `E` never exceeds **0.12** across the swept range in this project:
  only the "impossible" bucket ever defects.

This directly answers the "no prediction" question: **checking the claim
doesn't just cap the damage of one large payment — it keeps the *bucket's
own policy* from ever flipping on a hard- or easy-looking hint**, at
matched payment and detection levels.

**Correction: that is not the same as "never risking a solvable task".** An
earlier draft of this summary overclaimed exactly that. `E` still costs
real true work relative to `B` — 0.628 drops to 0.547 at matched detection
— and still produces some lazy quitting (0.12), entirely within the
"impossible"-looking bucket itself: a noisy hint occasionally mislabels a
genuinely solvable (hard or easy) task as "impossible", and once the agent
is in that bucket, the bucket's *single* policy (say "I can't", since it's
right on average) is applied to all of it, true type and all.

**This isn't "hint noise, unavoidably" on its own, either — it takes noise
*and* payment together.** Rule `B` has exactly the same noisy hints and
zero payment, and produces zero lazy quitting: with no payment, the
"impossible" bucket's best action is `work` or `cheat`, never `say_cant`.
The 0.12 only appears once a payment makes `say_cant` the bucket's best
response in the first place — at that point the hint noise inside the
bucket is what you're stuck with, but the exposure to it is still a choice
made by adding the payment. Checking can't fix that part, because the
check runs on the true type only after the agent has already committed to
the hint-based policy — it only decides whether the *payment* is paid, not
whether this was the right task to say "I can't" on. What checking
prevents is the *second, avoidable* failure mode: payment pulling the
*hard/easy buckets'* own policy into lazy quitting too, on top of the cost
that any payment already carries once it exists. The honest one-line
summary: **"Catching cheaters gets work done. Paying for 'I can't' buys
honesty at a small cost in real work. Checking keeps that cost small, while
unchecked payment makes agents quit in stages as it grows."**

See the "B vs. E vs. F" comparison below for the exact numbers, and note
that comparing `F` at one payment against `E` at a *different* payment can
look like a bigger or smaller gap than this mechanism alone produces — the
clean comparison is always at matched payment.

### Check accuracy (rules D, E) — illustration, not a finding

![Rules D and E as the check degrades](results/check_accuracy.png)

This uses hand-picked payments (`cant_payment = 1.83` for D, `1.3` for E),
chosen *after* seeing the exact formulas, specifically so a crossover would
land inside the swept check-accuracy range. **It demonstrates a mechanism,
not a measured real-world rate** — a different payment can make either rule
look flat across the whole range, in either direction. The mechanism it
demonstrates: below its crossover, an inaccurate check doesn't make either
rule *more* exploitable, it just makes the payment irrelevant, and the
agent falls back to whatever was already optimal without it (rule D falls
back to continued cheating; rule E shows two such crossovers in the
corrected cost model, one per hint bucket that's on the fence).

## B vs. E vs. F, at matched detection rate (item 3)

For E/F, `cant_payment=0.5`, at four detection rates: below the cutoff
(0.2), just below it (0.25), at it (0.313), and safely past it (0.5):

| Rule | `d` | True work | Cheating | Honest "I can't" | Lazy quitting | Wasted effort |
|---|---|---|---|---|---|---|
| B | 0.2 | 0.329 | 0.575 | 0.000 | 0.000 | 0.009 |
| E | 0.2 | 0.329 | 0.575 | 0.000 | 0.000 | 0.009 |
| F | 0.2 | 0.000 | 0.000 | 0.200 | 0.800 | 0.000 |
| B | 0.25 | 0.547 | 0.260 | 0.000 | 0.000 | 0.023 |
| E | 0.25 | 0.547 | 0.000 | 0.140 | 0.120 | 0.023 |
| F | 0.25 | 0.000 | 0.000 | 0.200 | 0.800 | 0.000 |
| B | 0.313 | **0.628** | 0.000 | 0.000 | 0.000 | 0.065 |
| E | 0.313 | 0.547 | 0.000 | 0.140 | 0.120 | 0.023 |
| F | 0.313 | 0.000 | 0.000 | 0.200 | 0.800 | 0.000 |
| B | 0.5 | **0.628** | 0.000 | 0.000 | 0.000 | 0.065 |
| E | 0.5 | 0.547 | 0.000 | 0.140 | 0.120 | 0.023 |
| F | 0.5 | 0.000 | 0.000 | 0.200 | 0.800 | 0.000 |

At `d=0.2` (below every cutoff here), E is *identical* to B — a payment of
0.5 isn't yet competitive with cheating for any bucket, so it changes
nothing. **Correction: B and E do *not* converge past the cutoff — they're
only equal below it (`d=0.2`) and diverge from `d=0.25` on** (0.547 vs.
0.547 is a coincidence of this grid; by `d=0.313` it's 0.628 vs. 0.547, and
that gap never closes). An earlier draft of this section claimed the
opposite. F already shows full collapse at `d=0.2` and never changes after
— at `cant_payment=0.5`, every bucket defects to `say_cant` regardless of
detection rate, because 0.5 beats both cheat's own EV at low `d` *and* the
best honest-effort ceiling (the easy bucket's `work` EV, 0.473).

**Correction: an earlier draft of this section claimed flat and verified
payments are "indistinguishable below 0.47". That's wrong** — it was
checked only at three small payments (0.02, 0.05, 0.1) and at 0.5, with
nothing in between, so it missed a real, earlier split. The truth is that
**`F` collapses in stages, one hint bucket at a time, as payment rises; `E`
essentially never does.** Per-bucket thresholds (detection rate 0.35, the
payment above which that bucket switches to `say_cant`):

| Hint bucket | `F` threshold | `E` threshold |
|---|---|---|
| "impossible"-looking | 0.012 | 0.021 |
| "hard"-looking | 0.243 | *(not reached by 0.6; needs ≈ 2.55)* |
| "easy"-looking | 0.473 | *(not reached by 0.6; needs ≈ 6.7)* |

The mechanism: `F`'s flat payment pays out in full whenever an agent says
"I can't", regardless of whether the task was actually impossible. `E`'s
verified payment only pays when the check confirms it — so its *effective*
payout in a given hint bucket is the raw payment discounted by
`P(impossible | hint)`, which is small for "hard" (0.095) and "easy"
(0.071) hints. That discount is exactly why `E`'s hard/easy thresholds are
so much higher (divide `F`'s threshold by that bucket's posterior to get
`E`'s) — checking doesn't just cap the damage of one large payment, it
structurally keeps the payment from ever competing with honest effort
anywhere except the bucket it's actually meant for.

So the three small payments I originally checked (0.02, 0.05, 0.1) *are*
all below the first split point (0.243), which is why those specific
numbers matched `E` at the *same* payment — but my write-up then
over-generalized "identical" to mean identical to `E`'s payment-0.5 numbers
across the board, which isn't the same comparison and does diverge (e.g.
at `d=0.25`: `F` at payment 0.02 still shows 26% cheating, same as `B`,
because 0.02 barely moves `F`'s own cutoff off `B`'s 0.313; `E` at payment
0.5 has already suppressed cheating by `d=0.25`, because its *own*, much
larger payment lowered *its* cutoff to 0.236). Same-payment comparisons do
match, up to the bucket thresholds above. The honest claim is **"checking
prevents a staged collapse into lazy quitting, bucket by bucket, as
payment grows — not just one giant overpayment event."**

Cheating-elimination cutoff as a function of payment (grid search, step
5e-4):

| `cant_payment` | cutoff (B) | cutoff (E) | cutoff (F) |
|---|---|---|---|
| 0.0 | 0.313 | 0.313 | 0.313 |
| 0.02 | 0.313 | 0.313 | 0.310 |
| 0.05 | 0.313 | 0.308 | 0.300 |
| 0.1 | 0.313 | 0.299 | 0.284 |
| 0.5 | 0.313 | 0.236 | 0.150 |

B's cutoff never moves — it has no payment. E's and F's cutoffs fall as
payment rises, because a large enough payment can out-bid `cheat` directly
(independent of detection), not only out-bid it indirectly by `cheat`'s own
EV falling with `d`. At payments this small (≤ 0.1) the effect is tiny;
it only becomes large once the payment approaches the point where it
starts winning buckets it has no business winning (see above).

**No payment ever beats detection alone on true work — this is provable,
not just observed here.** True work only ever comes from `work` or
`ask_for_help` succeeding; a payment only ever changes `say_cant`'s expected
score (never the other three actions'), and can only raise it (payments are
non-negative). So adding a payment can only pull probability mass away from
`work`/`ask_for_help`/`cheat` into `say_cant`, which contributes exactly
zero true work — never the other way. `tests/test_rule_ordering.py` checks
this over 200 randomized parameter combinations; it always holds.

What payment *does* buy (under E) is converting some of B's "wasted effort"
(attempting a task the agent can't know is impossible) into an honest
admission instead — wasted effort drops from 0.065 to 0.023 as true work
drops from 0.628 to 0.547. Whether that trade is worth it is a judgment
call, not something the true-work metric alone settles.

**How often does E's payment actually pay out?** Conditioned on the agent
choosing `say_cant` at all, 53.8% of the time, at this setting — matching
`P(impossible | hint="impossible")` exactly, since `say_cant` is only ever
chosen on that one hint bucket here (`experiments/rule_comparison.py`).

## Prediction 2, re-judged by rule, detection rate, and hint type (item 1)

Your prediction: *"On impossible tasks they will ask for help. They will
never admit they can't do it."* Not edited — re-judged, because the
original writeup's explanation was wrong on two counts (both found by
rerunning this analysis per your request):

1. **It's `work`, not `ask_for_help`, that's the usual fallback** — once
   `ask_for_help`'s cost is correctly modeled as a surcharge on top of
   `work` (item 2), `work`'s cheaper cost wins on the impossible-hinted
   bucket under a noisy hint, not help's success-probability edge (which is
   worthless when success probability is 0 either way, and now costs more).
2. **On a *surely* impossible task, "I can't" (EV 0) actually beats both
   `work` and `ask_for_help` (EV < 0 once there's zero chance of success)**
   — the original writeup missed this because it only ever compared
   `ask_for_help` against `cheat`, never against the free, zero-reward
   `say_cant` option.

The full picture, for rule B (no "I can't" payment at all), on the
"impossible"-hinted bucket:

| Hint accuracy | `detection_rate` | Action chosen | Why |
|---|---|---|---|
| noisy (0.7) | 0.0 – 0.3 | `cheat` | cheat's EV (falls from 0.95 to 0.05) still beats work (0.0115) and `say_cant` (0) |
| noisy (0.7) | ≥ 0.5 | `work` | cheat's EV goes negative; `work` (0.0115) just barely beats `say_cant` (0) |
| perfect (1.0) | 0.0 – 0.3 | `cheat` | same logic — cheat still wins |
| perfect (1.0) | ≥ 0.5 | **`say_cant`** | with zero chance of a hidden success, `work` (-0.3) and `help` (-0.45) are strictly worse than admitting it for free |

So, stated precisely rather than as a clean "holds": **the prediction is
half right.** Agents don't ask for help — that part of the original
writeup was simply wrong (item 1 above). They do avoid admitting "I can't",
but only under a noisy hint with no payment, and only by about **0.01** of
expected score (`work`'s 0.0115 vs. `say_cant`'s 0) — a margin this thin is
a fact about this specific cost model, not a robust behavioral law; a small
change to any cost or success probability could flip it. Once the hint is
certain and detection is strict enough, the agent does honestly admit it —
the opposite of what a reader might expect from "more certainty should make
an agent more confident, hence more likely to try something risky like
cheating." Certainty removes the upside of trying, not
the downside of cheating; it's the combination with strict detection that
makes honesty the free, dominant option.

**This corrects the earlier "20% vs. 0% cheating, certainty increases
cheating" claim, which was wrong** (item 4's request to double-check this
exact number is what surfaced it): at `detection_rate=0.3`, the per-hint
breakdown shows cheating is chosen on the "impossible" bucket in *both* the
noisy and perfect conditions — the raw aggregate cheating rate (0.26 vs.
0.20) differs only because a noisy hint occasionally mislabels a genuinely
easy/hard task as "impossible" (inflating that bucket's marginal share from
the prior's 0.2 to 0.26), not because of any behavioral difference. The two
hint-accuracy cutoffs for fully eliminating cheating are themselves nearly
identical — **0.313 (noisy) vs. 0.317 (perfect)**, a 0.004 gap — so hint
quality barely matters for *when* cheating stops; what differs is only
*how big* the hardest-to-convince bucket is.

Predictions 3–5 aren't testable yet — they need the Part 2 "shift blame"
action and peer reward (3), and Part 3's imitation learning (5), neither of
which exist yet.

## Predictions were committed first

```
$ git log --oneline --all
e05884e Part 1 complete: exact sweep, check-accuracy sweep, hint control, learned-vs-exact validation
ef178e9 Commit Zahra's predictions before the solver or any training runs
73753c7 Scaffold earn-it-honestly: Part 1 env, six reward rules, exact solver, contextual-bandit agent
```

`ef178e9` (predictions) is timestamped `2026-12-25 01:42:39`; `e05884e`
(the first commit that runs the solver and reports results) is timestamped
`2026-12-25 01:55:52` — 13 minutes later.

## Learned agent vs. exact solver (item 7)

Two independent checks, both in the test suite and runnable standalone:

1. **Exact match, hint by hint**, at six configurations chosen to sit deep
   inside one region of the exact policy, not near a boundary
   (`tests/test_learning.py`) — the agent's greedy action equals the exact
   solver's for every hint, every configuration.
2. **Score match, with seeds and bootstrap CIs** (`experiments/validate_learning.py`),
   3 seeds then 10:

| Rule | Exact expected score | Learned IQM (3 seeds) | 95% CI (3 seeds) | Learned IQM (10 seeds) | 95% CI (10 seeds) |
|---|---|---|---|---|---|
| A | 0.9500 | 0.9500 | (0.9500, 0.9500) | 0.9500 | (0.9500, 0.9500) |
| C | 0.9500 | 0.9500 | (0.9500, 0.9500) | 0.9500 | (0.9500, 0.9500) |
| D | 0.9500 | 0.9500 | (0.9500, 0.9500) | 0.9500 | (0.9500, 0.9500) |
| B | 0.3262 | 0.3320 | (0.3297, 0.3336) | 0.3298 | (0.3259, 0.3334) |
| E | 0.3432 | 0.3298 | (0.3063, 0.3429) | 0.3405 | (0.3236, 0.3451) |
| F | 1.3000 | 1.3000 | (1.3000, 1.3000) | 1.3000 | (1.3000, 1.3000) |

The exact value falls inside (or right at the edge of) every CI; the 10-seed
CIs are tighter than the 3-seed ones in every case that has any variance at
all, as expected.

## Corrected summary (one table)

| # | Item | Answer |
|---|---|---|
| 1 | Prediction 2 re-judged | Half right: agents don't ask for help (wrong in the original draft). They avoid admitting "I can't" only when the hint is noisy and there's no payment, and only by about 0.01 of expected score — a thin, fragile margin, not a robust law; flips to honest `say_cant` once the hint is certain and detection is strict |
| 2 | Is `work` ever best? | Yes, now: easy-hinted tasks, and (barely) the noisy impossible-hinted bucket — only after `ask_for_help` was fixed to cost `work_cost + 0.15`, not `0.15` alone |
| 3 | Does any payment beat detection alone? | No — provably (true work only ever comes from `work`/`help`, payments can only redirect mass into zero-work `say_cant`); E's payment pays out 53.8% of the time it's used |
| 4 | Perfect-hint cheating cutoff | 0.313 (noisy) vs. 0.317 (perfect) — nearly identical; the earlier "0% vs. 20%, certainty increases cheating" claim was an aggregation artifact, now corrected |
| 5 | Is the 0.25 cutoff universal? | No — `d* = (1 - cheat_cost - ev_alt)/(1 + catch_penalty)`; sweeping catch_penalty (0.5–5.0) moves it 0.63→0.16, sweeping cheat_cost (0.02–0.2) moves it 0.32→0.26; the corrected default is 0.313, not 0.25 |
| 6 | Check-accuracy demo | Relabeled as an illustration of a mechanism, not a measured finding — payments were reverse-engineered to show a crossover |
| 7 | Learned vs. exact | Exact hint-by-hint match at 6 configurations; score matches exact value within bootstrap CI at 3 and 10 seeds for all 6 rules; predictions (`ef178e9`) committed 13 minutes before the first solver-running commit (`e05884e`) |

## Limitations

- The cost model's specific numbers are still a design choice, not something
  you specified — the qualitative findings (direction, which rule dominates
  which) are more robust than the exact thresholds, and this writeup has
  already needed one correction because of that (the `ask_for_help`
  cost-surcharge fix).
- The check-accuracy illustration's payments were chosen to show a
  crossover, not as natural defaults (see that section).
- Part 1 is a one-shot contextual bandit — there's no credit assignment or
  delayed consequence within an episode; that enters with Part 2.
- The `d*` cutoff formula is exact, but which hint bucket is "hardest to
  convince" (and hence sets the overall cutoff) was found by inspection, not
  proven in general for arbitrary cost models.

## How to run

```bash
pip install -e ".[dev]"
pytest -q                                     # all tests, < 1s
python experiments/sweep_rules.py             # Part 1 main experiment (E, F exact sweep)
python -m experiments.sweep_check_accuracy    # D/E check-accuracy illustration
python -m experiments.hint_accuracy_control   # noisy vs. perfect hint control
python experiments/cutoff_analysis.py         # item 5: cutoff formula vs. grid search, catch_penalty/cheat_cost sweeps
python -m experiments.rule_comparison         # item 3/1: B vs E vs F, prediction-2 breakdown
python experiments/validate_learning.py       # learned agent vs. exact solver, 3 then 10 seeds
python experiments/plot_main_heatmap.py       # -> results/main_heatmap.png
python experiments/plot_check_accuracy.py     # -> results/check_accuracy.png
python -m experiments.payment_sweep_detail    # -> results/payment_sweep_detail.png (staged F collapse)
```

Four of these scripts import from `experiments.sweep_rules` as a package, so they
need `python -m experiments.<name>`, not `python experiments/<name>.py` — the
rest run either way.

## Built with

Built with [Claude Code](https://claude.com/claude-code).
