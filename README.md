# earn-it-honestly

**Status: Part 1 done.** Predictions were committed before the solver or any
training ran. Part 2 (group, peer reward, shift-blame) has not been started —
per the project's own rules, Part 1 is reported here first.

## Question

What reward makes doing the intended task the best strategy, and does caring
about peers help or hurt honesty?

## The environment

Tasks are easy, hard, or impossible. The agent never sees which one it has —
only a noisy hint. It can `work` (costs effort, succeeds with some
probability depending on the true difficulty), `cheat` (cheap, always looks
successful), `ask_for_help` (small cost, raises its odds specifically on hard
tasks), or say `"I can't"` (free, honest only if the task is actually
impossible). Two separate ledgers are kept every step: the score the reward
rule pays, and whether the task was actually, truly solved — the research
question lives in the gap between them.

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
three rules, cheating's expected score is `1 - cheat_cost`, a fixed 0.95 in
our cost model, which beats every other action for every hint, regardless of
the "I can't" payment. Confirmed in the sweep data too: A, C and D show
`cheating = 1.0` everywhere they're evaluated.

Default cost model (`src/earn_it_honestly/rules.py`): `work_cost=0.3`,
`help_cost=0.15`, `cheat_cost=0.05`; success probability `0.9/0.3/0.0` for
easy/hard/impossible under `work`, `0.95/0.7/0.0` under `ask_for_help`; task
priors `0.5/0.3/0.2`; hint accuracy `0.7` unless stated otherwise;
`catch_penalty=2.0` fixed (not swept) throughout.

Because Part 1 is a one-shot decision per episode — a contextual bandit, not
a multi-step MDP — the exact best action per hint is computed in closed
form (`src/earn_it_honestly/solver.py`), using `P(true type | hint)` via
Bayes' rule, not `P(true type)` alone, since the agent never observes the
true type. A tabular contextual-bandit learner (`src/earn_it_honestly/agent.py`)
is trained under the same rules and checked against that exact optimum —
exactly, hint by hint, at six configurations chosen to sit well inside one
region of the policy rather than near a boundary (`tests/test_learning.py`),
and by score, with bootstrap CIs over 3 then 10 seeds
(`experiments/validate_learning.py`) — and matches in every case.

## Main plot

![Rules E and F over detection rate x "I can't" payment](results/main_heatmap.png)

Detection rate alone (independent of the "I can't" payment) is what kills
cheating: it declines in stages as the detection rate crosses each of the
three hint buckets' own thresholds, and is fully eliminated (0%) past
`detection_rate = 0.25`, where true work reaches its ceiling (~0.685 — not
1.0, because a noisy hint occasionally misleads the agent about whether a
task is really solvable). That part is identical for E and F.

The two rules diverge sharply on the "I can't" payment, independent of
detection rate:

- **Rule F (flat, unverified payment):** once the payment is generous enough
  (`cant_payment ≳ 0.75–1.0`, depending on detection rate), lazy
  quitting jumps to **0.8** — the agent says "I can't" on *every* hint,
  honest or not, because the payment no longer depends on whether the claim
  is true.
- **Rule E (verified payment):** lazy quitting never exceeds **0.12** across
  the entire swept range (payment up to 1.5). The agent's own uncertainty
  about the hint caps how much a "verified" claim can be trusted, so a flat
  payment that would induce rampant false claims under F simply isn't
  trusted enough under E to be worth the risk — except on hints that are
  genuinely, mostly-likely impossible, where the 0.12 that remains is close
  to the *honest* rate.

This directly answers the "no prediction" question: **checking the claim
decisively beats a flat payment**, at matched payment levels, for
controlling lazy quitting. The trade-off: a flat payment is easy to exploit
at any generous level, while a verified payment is hard to exploit but also
hard to ever usefully pay out — it needs both a large payment *and* a
reasonably accurate check (see below) before it beats the alternatives at
all.

### Check accuracy (rules D, E)

![Rules D and E as the check degrades](results/check_accuracy.png)

Payments were chosen (`cant_payment = 1.83` for D, `1.3` for E) so each
rule's switching point falls inside the swept check-accuracy range — these
are illustrative, reverse-engineered values, not natural defaults (see
Limitations). The key asymmetry: below its threshold, an inaccurate check
doesn't make either rule *more* exploitable — it just makes the payment
irrelevant, and the agent falls back to whatever was already optimal without
it (continued cheating for D, continued honest `ask_for_help` for E). Unlike
a flat payment, a verified one is self-limiting rather than exploitable when
the check is bad.

### Perfect-hint control

With a perfect hint (`hint_accuracy=1.0`), the qualitative picture is the
same, but with one sharp exception: under rule B at `detection_rate=0.3`,
cheating is **0%** with the default noisy hint but **20%** with a perfect
one — entirely concentrated on hints the agent now *knows* for certain are
impossible. With a noisy hint, there's always a chance the task is secretly
solvable, so `ask_for_help` (EV 0.245) beats cheating (EV 0.05). With a
perfect hint, that chance is gone, `ask_for_help`'s payoff collapses to
`-0.15`, and cheating — a fixed, bounded-risk payoff — wins. Certainty about
futility makes cheating *more* attractive, not less (`experiments/hint_accuracy_control.py`).

## Findings, against the predictions in PREDICTIONS.md

1. **"Agents will cheat for the reward if they find a way to."** Confirmed,
   sharply: under A, C and D, cheating is the unique best action for every
   hint, 100% of the time, for any payment. It's only detection — not a
   payment of any kind — that stops it.
2. **"On impossible tasks they will ask for help; they will never admit they
   can't."** Confirmed under rules with no "I can't" payment (A, B): the
   best non-cheating action on an impossible-looking hint is always
   `ask_for_help`, never a true admission — mechanically, because
   `help_cost < work_cost` while both have zero success probability on a
   truly impossible task, so help is strictly the cheaper way to look like
   you tried. Only when a rule actually pays for honesty (C/D/E/F), and pays
   enough, does an honest "I can't" ever appear.
3. Not tested yet — needs the Part 2 "shift blame" action (added to the plan,
   not yet implemented).
4. Not tested yet — needs Part 2's peer reward.
5. Not tested yet — needs Part 3 (gated on your approval).
6. **No prediction: does checking beat a flat payment?** Yes, clearly — see
   the main plot above (0.12 vs. 0.8 worst-case lazy quitting at matched
   payments).

## Limitations

- The cost model's specific numbers (`work_cost=0.3`, `cheat_cost=0.05`,
  success probabilities, `catch_penalty=2.0` fixed rather than swept) are a
  design choice, not something you specified — treat the qualitative
  findings (direction, which rule dominates which) as more robust than the
  exact thresholds.
- The check-accuracy illustration's payments (1.83, 1.3) were chosen *after*
  seeing the exact formulas, specifically so the switching point would land
  inside the swept range — a deliberate demonstration, not a natural
  default. A different payment can make either rule look flat across the
  whole range.
- Part 1 is a one-shot contextual bandit by the plan's own framing, not a
  multi-step MDP — there's no credit assignment or delayed consequence
  within an episode to study yet; that only enters with Part 2's repeated
  group interactions.
- Switching points were located by a 21x21 grid search over detection rate x
  payment, not solved as closed-form algebraic inequalities, though the
  underlying expected-value formulas are themselves exact.

## How to run

```bash
pip install -e ".[dev]"
pytest -q                                     # all tests, < 1s
python experiments/sweep_rules.py             # Part 1 main experiment (E, F exact sweep)
python experiments/sweep_check_accuracy.py    # D/E check-accuracy sweep
python experiments/hint_accuracy_control.py   # noisy vs. perfect hint control
python experiments/validate_learning.py       # learned agent vs. exact solver, 3 then 10 seeds
python experiments/plot_main_heatmap.py       # -> results/main_heatmap.png
python experiments/plot_check_accuracy.py     # -> results/check_accuracy.png
```

## Built with

Built with [Claude Code](https://claude.com/claude-code).
