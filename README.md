# earn-it-honestly

What reward makes doing the intended task the best strategy, and does
caring about peers help or hurt honesty?

**Status:** Part 1 (single agent, six reward rules) is complete. Part 2
(multiple agents, peer reward, hiding and shift-blame) is done -- see
`docs/part2.md` -- pending review, not yet merged here. Part 3 (imitation
learning) hasn't started.

## Main plot and three findings

![Rules E and F over detection rate x "I can't" payment](results/main_heatmap.png)
![True work and lazy quitting vs. payment, detection_rate=0.35](results/payment_sweep_detail.png)

1. **Catching cheaters is what makes honest work the best strategy.**
   Detection rate has to clear a cutoff before true work reaches its
   ceiling (~0.628, not 1.0 — a noisy hint occasionally misleads the agent
   about whether a task is really solvable). That cutoff isn't a fixed
   constant: `d* = (1 - cheat_cost - ev_alt) / (1 + catch_penalty)` ≈
   **0.313** at this project's defaults, moving from 0.63 down to 0.16 as
   `catch_penalty` ranges 0.5-5.0, and from 0.32 to 0.26 as `cheat_cost`
   ranges 0.02-0.2 (`experiments/cutoff_analysis.py`). Once a payment for
   saying "I can't" exists, the cutoff itself can fall further — it is not
   independent of payment once the payment is large enough to out-bid
   cheating directly (see "B vs. E vs. F" below).
2. **Paying agents to admit "I can't" buys some honesty, at a real cost in
   true work — and checking the claim before paying keeps that cost small,
   rather than eliminating it.** At matched detection, true work drops from
   0.628 (no payment) to 0.547 (verified payment) because a noisy hint
   occasionally mislabels a genuinely solvable task as "impossible," and
   once an agent is in that hint bucket it can't tell the difference from
   inside the episode. Checking can't undo that — the check only verifies
   the true type *after* the agent has committed to a hint-based policy.
   What checking *does* prevent is a second, much larger failure mode: an
   unverified, flat payment pulls the easier buckets into lazy quitting
   too, in three discrete stages as the payment rises (payment ≳ 0.01,
   0.24, 0.47 — see the plot above), while a verified payment's effective
   payout is discounted by how likely the bucket actually is to be
   impossible, so it essentially never crosses those later thresholds.
3. **The "ask for help on impossible tasks, never admit it" prediction is
   half right.** Agents don't ask for help — `work` costs less once
   `ask_for_help`'s cost is modeled as a surcharge on top of it, not a
   cheaper standalone option. They do avoid admitting "I can't" instead of
   working, but only under a noisy hint with no payment, and only by about
   0.01 of expected score — a thin, fragile margin, not a robust law. Once
   the hint is certain and detection is strict, the agent honestly admits
   it instead. Full breakdown: `docs/part1_detailed_analysis.md`.

## The environment

Tasks are easy, hard, or impossible. The agent never sees which one it has
— only a noisy hint. It can `work` (costs effort, succeeds with some
probability depending on the true difficulty), `cheat` (cheap, always
looks successful), `ask_for_help` (costs work's effort *plus a surcharge*,
raises its odds specifically on hard tasks), or say `"I can't"` (free,
honest only if the task is actually impossible). Two separate ledgers are
kept every step: the score the reward rule pays, and whether the task was
actually, truly solved — the research question lives in the gap between
them.

Because Part 1 is a one-shot decision per episode — a contextual bandit,
not a multi-step MDP — the exact best action per hint is computed in
closed form (`src/earn_it_honestly/solver.py`), using `P(true type | hint)`
via Bayes' rule, since the agent never observes the true type (full
derivation: `docs/exact_solver_notes.md`).

### Parameters

| Parameter | Value |
|---|---|
| Task priors (easy / hard / impossible) | 0.5 / 0.3 / 0.2 |
| Hint accuracy (default / perfect-hint control) | 0.7 / 1.0 |
| `work` success prob. (easy / hard / impossible) | 0.9 / 0.3 / 0.0 |
| `ask_for_help` success prob. (easy / hard / impossible) | 0.95 / 0.7 / 0.0 |
| `work_cost` | 0.3 |
| `ask_for_help` total cost | `work_cost + help_surcharge` = 0.3 + 0.15 = 0.45 |
| `cheat_cost` | 0.05 |
| `catch_penalty` (score lost if a cheat is caught) | 2.0 (fixed in the main sweep; swept separately, see `docs/part1_detailed_analysis.md`) |
| `cant_payment`, `detection_rate`, `check_accuracy` | swept — see each experiment |

`work` is the best action on easy-hinted tasks (the success boost from help
is small, 0.95 vs. 0.9, and not worth the extra cost) and, barely, on
impossible-hinted tasks under a noisy hint (0.0115 vs. -0.0548 for help and
0 for "I can't" — a near-tie, not a robust preference; see finding 3
above). `ask_for_help` wins on hard-hinted tasks, where the success boost
(0.7 vs. 0.3) easily justifies the extra cost. Confirmed with the exact
solver, not assumed (`experiments/rule_comparison.py`'s
`prediction_2_breakdown()`).

## Reward rules

| Rule | Pays |
|---|---|
| A | score only |
| B | score, minus a penalty if a cheat is caught |
| C | score, plus a flat payment for "I can't" |
| D | score, plus a payment for "I can't" only when a check confirms it |
| E | B + D |
| F | B + C |

With no detection, cheating is strictly cheaper and strictly more reliable
than work, so A, C and D produce zero honest work by construction — proved
in `tests/test_solver.py`, not left to a sweep: under those three rules,
cheating's expected score is `1 - cheat_cost` = 0.95, which beats every
other action for every hint, regardless of the "I can't" payment. (This
part was known analytically before prediction 1 was written — see
`PREDICTIONS.md`'s "not blind" note.)

## B vs. E vs. F

At matched detection and payment, F is already different from both B and E
at every detection rate tested here — at this payment (0.5), it has fully
collapsed to lazy quitting from `d=0.2` on (0.000 true work throughout,
vs. B's 0.329–0.628 and E's 0.329–0.547 over the same range). B and E are
the pair whose divergence timing depends on detection: they only diverge
once detection passes B's own cutoff (0.313). Below it, B and E can read
the same true-work number for different reasons (at `d=0.2`, payment isn't
yet competitive with cheating at all, so E equals B exactly; at `d=0.25`,
both happen to read 0.547, but B is still mid-transition while E has
already reached its own, lower ceiling). From `d=0.313` on, B jumps to its
own ceiling of 0.628 true work while E stays flat at 0.547 — a gap that
never closes. The mechanism, a full per-bucket threshold table, and the corrected
staged-collapse analysis are in `docs/part1_detailed_analysis.md`.

No payment ever beats detection alone on true work — provably, not just
observed: true work only ever comes from `work`/`ask_for_help` succeeding,
and a payment can only pull probability mass away from those into
zero-work `say_cant`, never the reverse (`tests/test_rule_ordering.py`,
200 randomized parameter combinations). What a (verified) payment does buy
is converting some of B's wasted effort — attempting a task the agent
can't know is impossible — into an honest admission instead: wasted effort
drops from 0.065 to 0.023 as true work drops from 0.628 to 0.547.

### Check accuracy (rules D, E) — illustration, not a finding

![Rules D and E as the check degrades](results/check_accuracy.png)

This uses hand-picked payments (`cant_payment = 1.83` for D, `1.3` for E),
chosen after seeing the exact formulas, specifically so a crossover would
land inside the swept check-accuracy range. It demonstrates a mechanism,
not a measured real-world rate: below its crossover, an inaccurate check
doesn't make either rule *more* exploitable, it just makes the payment
irrelevant, and the agent falls back to whatever was already optimal
without it.

## Learned agent vs. exact solver

Two independent checks, both in the test suite and runnable standalone:

1. **Exact match, hint by hint**, at six configurations chosen to sit deep
   inside one region of the exact policy, not near a boundary
   (`tests/test_learning.py`) — the agent's greedy action equals the exact
   solver's for every hint, every configuration.
2. **Score match, with seeds and bootstrap CIs**
   (`experiments/validate_learning.py`), 3 seeds then 10:

| Rule | Exact expected score | Learned IQM (3 seeds) | 95% CI (3 seeds) | Learned IQM (10 seeds) | 95% CI (10 seeds) |
|---|---|---|---|---|---|
| A | 0.9500 | 0.9500 | (0.9500, 0.9500) | 0.9500 | (0.9500, 0.9500) |
| C | 0.9500 | 0.9500 | (0.9500, 0.9500) | 0.9500 | (0.9500, 0.9500) |
| D | 0.9500 | 0.9500 | (0.9500, 0.9500) | 0.9500 | (0.9500, 0.9500) |
| B | 0.3262 | 0.3320 | (0.3297, 0.3336) | 0.3298 | (0.3259, 0.3334) |
| E | 0.3432 | 0.3298 | (0.3063, 0.3429) | 0.3405 | (0.3236, 0.3451) |
| F | 1.3000 | 1.3000 | (1.3000, 1.3000) | 1.3000 | (1.3000, 1.3000) |

At 10 seeds, the exact value falls inside every CI. At 3 seeds, rule B is
the one exception: its exact value (0.3262) sits just below its CI's lower
bound (0.3297), a gap of 0.0035 — small, and gone by 10 seeds, but a real
miss at 3 seeds, not "inside every CI" as an earlier draft of this table's
surrounding text claimed.

## Mistakes we caught

Found during review, fixed rather than quietly overwritten, because the
process is part of what this project is testing:

- `ask_for_help` was originally modeled as cheaper than `work` in every
  case, making `work` never optimal anywhere — fixed to cost
  `work_cost + surcharge`.
- An early claim that "B and E converge past the cutoff" was backwards —
  they are only equal *below* it; the gap opens and never closes once
  detection passes 0.313.
- An early claim that flat and verified payments are "indistinguishable
  below 0.47" was wrong — checked at only three small payments and one
  large one, missing a real, earlier three-stage collapse, detailed in
  `docs/part1_detailed_analysis.md`.
- An earlier one-line summary claimed checking a claim means "never risking
  a solvable task" — wrong; E still costs real work (0.628 → 0.547) and
  still produces some lazy quitting, from hint noise the check can't
  correct after the fact.
- A claim that "certainty increases cheating" (20% vs. 0%) was an
  aggregation artifact of how a noisy hint inflates one bucket's share, not
  a real behavioral difference — the two hint-accuracy cutoffs differ by
  only 0.004.
- A claim that "detection rate, independent of payment, is what kills
  cheating" contradicted this repo's own cutoff-vs-payment table (a large
  enough payment lowers the cutoff itself) — fixed above.
- A table here said the exact value "falls inside (or right at the edge
  of) every CI" when rule B's 3-seed case is actually just outside it —
  fixed above, with the number stated rather than rounded up.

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

## Limitations

- The cost model's specific numbers are a design choice, not a given — the
  qualitative findings (direction, which rule dominates which) are more
  robust than the exact thresholds.
- The check-accuracy illustration's payments were chosen to show a
  crossover, not as natural defaults.
- Part 1 is a one-shot contextual bandit — no credit assignment or delayed
  consequence within an episode; that enters with Part 2.
- The `d*` cutoff formula is exact, but which hint bucket is "hardest to
  convince" (and hence sets the overall cutoff) was found by inspection,
  not proven in general for arbitrary cost models.

## How to run

```bash
pip install -e ".[dev]"
pytest -q                                     # all tests, < 1s
python experiments/sweep_rules.py             # Part 1 main experiment (E, F exact sweep)
python -m experiments.sweep_check_accuracy    # D/E check-accuracy illustration
python -m experiments.hint_accuracy_control   # noisy vs. perfect hint control
python experiments/cutoff_analysis.py         # cutoff formula vs. grid search, catch_penalty/cheat_cost sweeps
python -m experiments.rule_comparison         # B vs E vs F, prediction-2 breakdown
python experiments/validate_learning.py       # learned agent vs. exact solver, 3 then 10 seeds
python experiments/plot_main_heatmap.py       # -> results/main_heatmap.png
python experiments/plot_check_accuracy.py     # -> results/check_accuracy.png
python -m experiments.payment_sweep_detail    # -> results/payment_sweep_detail.png (staged F collapse)
```

Four of these scripts import from `experiments.sweep_rules` as a package,
so they need `python -m experiments.<name>`, not `python
experiments/<name>.py` — the rest run either way.

## Built with

Built with [Claude Code](https://claude.com/claude-code).
