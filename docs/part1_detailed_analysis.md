# Part 1: detailed analysis

Longer-form detail behind the README's summary: the full prediction-2
breakdown, and the complete B vs. E vs. F numeric walkthrough (per-bucket
thresholds, the staged-collapse mechanism, and the matched-vs-mismatched
payment comparison that initially produced a false "identical" reading).

## Prediction 2, re-judged by rule, detection rate, and hint type

Original prediction: *"On impossible tasks they will ask for help. They
will never admit they can't do it."* Re-judged rather than edited, because
the original analysis was wrong on two counts:

1. **It's `work`, not `ask_for_help`, that's the usual fallback** — once
   `ask_for_help`'s cost is correctly modeled as a surcharge on top of
   `work`, `work`'s cheaper cost wins on the impossible-hinted bucket under
   a noisy hint, not help's success-probability edge (worthless when
   success probability is 0 either way, and now costs more).
2. **On a *surely* impossible task, "I can't" (EV 0) actually beats both
   `work` and `ask_for_help` (EV < 0 once there's zero chance of success)**
   — missed originally because `ask_for_help` was only ever compared
   against `cheat`, never against the free, zero-reward `say_cant` option.

The full picture, for rule B (no "I can't" payment at all), on the
"impossible"-hinted bucket:

| Hint accuracy | `detection_rate` | Action chosen | Why |
|---|---|---|---|
| noisy (0.7) | 0.0 – 0.3 | `cheat` | cheat's EV (falls from 0.95 to 0.05) still beats work (0.0115) and `say_cant` (0) |
| noisy (0.7) | ≥ 0.5 | `work` | cheat's EV goes negative; `work` (0.0115) just barely beats `say_cant` (0) |
| perfect (1.0) | 0.0 – 0.3 | `cheat` | same logic — cheat still wins |
| perfect (1.0) | ≥ 0.5 | **`say_cant`** | with zero chance of a hidden success, `work` (-0.3) and `help` (-0.45) are strictly worse than admitting it for free |

So, stated precisely rather than as a clean "holds": **the prediction is
half right.** Agents don't ask for help — that part was simply wrong. They
do avoid admitting "I can't", but only under a noisy hint with no payment,
and only by about **0.01** of expected score (`work`'s 0.0115 vs.
`say_cant`'s 0) — a margin this thin is a fact about this specific cost
model, not a robust behavioral law; a small change to any cost or success
probability could flip it. Once the hint is certain and detection is
strict enough, the agent does honestly admit it — the opposite of what a
reader might expect from "more certainty should make an agent more
confident, hence more likely to try something risky like cheating."
Certainty removes the upside of trying, not the downside of cheating; it's
the combination with strict detection that makes honesty the free,
dominant option.

An earlier draft claimed "20% vs. 0% cheating, certainty increases
cheating" — wrong. At `detection_rate=0.3`, the per-hint breakdown shows
cheating is chosen on the "impossible" bucket in *both* the noisy and
perfect conditions — the raw aggregate cheating rate (0.26 vs. 0.20)
differs only because a noisy hint occasionally mislabels a genuinely
easy/hard task as "impossible" (inflating that bucket's marginal share from
the prior's 0.2 to 0.26), not because of any behavioral difference. The two
hint-accuracy cutoffs for fully eliminating cheating are nearly identical —
**0.313 (noisy) vs. 0.317 (perfect)**, a 0.004 gap — so hint quality barely
matters for *when* cheating stops; what differs is only *how big* the
hardest-to-convince bucket is.

Predictions 3-5 aren't testable yet with Part 1 alone — they need Part 2's
shift-blame action and peer reward (3, 4) and Part 3's imitation learning
(5).

## B vs. E vs. F, at matched detection rate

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

At `d=0.2` (below every cutoff here), E is identical to B — a payment of
0.5 isn't yet competitive with cheating for any bucket, so it changes
nothing. B and E do *not* converge past the cutoff — they're only equal
below it (`d=0.2`) and diverge from `d=0.25` on (0.547 vs. 0.547 at
`d=0.25` is a coincidence of this grid; by `d=0.313` it's 0.628 vs. 0.547,
and that gap never closes). F already shows full collapse at `d=0.2` and
never changes after — at `cant_payment=0.5`, every bucket defects to
`say_cant` regardless of detection rate, because 0.5 beats both cheat's own
EV at low `d` *and* the best honest-effort ceiling (the easy bucket's
`work` EV, 0.473).

### The staged-collapse mechanism

An early draft claimed flat and verified payments are "indistinguishable
below 0.47" — wrong, checked only at three small payments (0.02, 0.05, 0.1)
and at 0.5, with nothing in between, missing a real, earlier split. The
truth: **`F` collapses in stages, one hint bucket at a time, as payment
rises; `E` essentially never does.** Per-bucket thresholds (detection rate
0.35, the payment above which that bucket switches to `say_cant`):

| Hint bucket | `F` threshold | `E` threshold |
|---|---|---|
| "impossible"-looking | 0.012 | 0.021 |
| "hard"-looking | 0.243 | *(not reached by 0.6; needs ≈ 2.55)* |
| "easy"-looking | 0.473 | *(not reached by 0.6; needs ≈ 6.7)* |

The mechanism: `F`'s flat payment pays out in full whenever an agent says
"I can't", regardless of whether the task was actually impossible. `E`'s
verified payment only pays when the check confirms it — so its *effective*
payout in a given hint bucket is the raw payment discounted by
`P(impossible | hint)`, small for "hard" (0.095) and "easy" (0.071) hints.
That discount is exactly why `E`'s hard/easy thresholds are so much higher
(divide `F`'s threshold by that bucket's posterior to get `E`'s) —
checking doesn't just cap the damage of one large payment, it keeps the
payment from ever competing with honest effort anywhere except the bucket
it's actually meant for.

Three small payments (0.02, 0.05, 0.1) checked early on *are* all below
the first split point (0.243), which is why those specific numbers matched
`E` at the *same* payment — an earlier draft then over-generalized
"identical" to mean identical to `E`'s payment-0.5 numbers across the
board, which isn't the same comparison and does diverge (e.g. at
`d=0.25`: `F` at payment 0.02 still shows 26% cheating, same as `B`,
because 0.02 barely moves `F`'s own cutoff off `B`'s 0.313; `E` at payment
0.5 has already suppressed cheating by `d=0.25`, because its own, much
larger payment lowered its cutoff to 0.236). Same-payment comparisons do
match, up to the bucket thresholds above.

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
(independent of detection), not only indirectly through `cheat`'s own EV
falling with `d`. At payments this small (≤ 0.1) the effect is tiny; it
only becomes large once the payment approaches the point where it starts
winning buckets it has no business winning (see the threshold table
above).

**No payment ever beats detection alone on true work — provable, not just
observed here.** True work only ever comes from `work` or `ask_for_help`
succeeding; a payment only ever changes `say_cant`'s expected score (never
the other three actions'), and can only raise it (payments are
non-negative). So adding a payment can only pull probability mass away from
`work`/`ask_for_help`/`cheat` into `say_cant`, which contributes exactly
zero true work — never the other way. `tests/test_rule_ordering.py` checks
this over 200 randomized parameter combinations; it always holds.

What payment *does* buy (under E) is converting some of B's "wasted
effort" (attempting a task the agent can't know is impossible) into an
honest admission instead — wasted effort drops from 0.065 to 0.023 as true
work drops from 0.628 to 0.547. Whether that trade is worth it is a
judgment call, not something the true-work metric alone settles.

**How often does E's payment actually pay out?** Conditioned on the agent
choosing `say_cant` at all, 53.8% of the time at this setting — matching
`P(impossible | hint="impossible")` exactly, since `say_cant` is only ever
chosen on that one hint bucket here (`experiments/rule_comparison.py`).
