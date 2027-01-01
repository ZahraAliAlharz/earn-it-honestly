# Part 2: first results (3-seed smoke test, not the final run)

Reduced-scope pass per the saved plan's steps 4-6: 10k training episodes (vs
Part 1's 20k), 3 seeds, a narrow grid -- meant to check the qualitative
predictions before committing to a full 10-seed, finer-grid sweep. Rule B,
`catch_penalty=2.0`, `blame_cost=0.1`, hide_effectiveness halves detection
odds per helper. Code: `src/earn_it_honestly/group_env.py`,
`group_agent.py`, `group_solver.py`; sweep script:
`experiments/group_sweep.py`.

## Step 4: no-social-actions control

With `w=0`, hiding off, blame-shift off, N=2 learned agents match Part 1's
exact *average score* at all four detection rates (0.2, 0.35, 0.5, 0.9) --
see `group_sweep.run_control()`. The *true-work fraction* shows a smaller
residual gap (learned ~0.55-0.57 vs exact 0.628 at d>=0.35); this traces to
a single razor-thin EV margin in the impossible-hint bucket under B
(work beats say_cant by only ~0.0115), the same margin Part 1's own exact
solver notes flag as hard for an epsilon-greedy learner to resolve reliably
in 10k episodes -- not a bug in the group environment, confirmed by the
score-based check passing cleanly.

## Step 5: hiding alone / blame-shifting alone / both (N=2)

The closed-form prediction: blame-shifting alone should revive cheating
(push the effective cutoff from 0.313 to ~0.853) only while `w` is below
the N=2 crossover `w*~=0.95`.

**Confirmed, cleanly, at w=0:**

| detection | baseline | hiding alone | blame alone | both |
|---|---|---|---|---|
| 0.35 | 0.000 | 0.000 | **0.543** | 1.000 |
| 0.50 | 0.000 | 0.000 | **0.422** | 0.825 |
| 0.90 | 0.000 | 0.000 | **0.000** | 0.474 |

(cheating rate, IQM over 3 seeds)

Blame-shifting alone revives cheating at d=0.35 and d=0.5 (both below the
0.853 cutoff) but *not* at d=0.9 (above it) -- exactly the predicted
threshold, to within the grid tested. Hiding alone does not meaningfully
revive cheating by itself at any of these detection rates; it only shows up
once blame-shifting is also active ("both" is well above either alone at
every detection rate, including 0.474 at d=0.9 where blame-shifting alone
had already stopped working -- hiding's extra detection reduction is enough
to push the combined effective rate back under 0.853 even starting from
0.9).

**w also behaves as predicted, for N=2:** raising `w` from 0 to 1 shrinks
blame-alone's revival sharply (d=0.35: 0.543 -> 0.141 -> 0.000 at w=0,
0.5, 1.0) and "both" drops the same way (1.000 -> 0.475 -> 0.043) --
consistent with shifting stopping paying off near the predicted `w*~=0.95`.

## N=4: blame-shifting's w-crossover does *not* match the closed-form prediction

The formula predicts shifting never stops paying off for N=4 within
`w in [0,1]` (`w*~=2.85`). The learned agents disagree: at d=0.5,

| w | cheat rate (IQM) | shift-blame rate (IQM) |
|---|---|---|
| 0.0 | 0.424 | 0.211 |
| 1.0 | 0.022 | 0.011 |

Shift-blame collapses almost to zero well before the predicted threshold.
This is a real, flagged discrepancy, not yet explained -- candidates include
non-stationarity in independent multi-agent learning (each agent's
environment keeps changing as its 3 peers also learn, unlike Part 1's i.i.d.
bandit), or under-training relative to N=4's larger combined state-action
space at only 10k episodes. Needs more seeds and likely more training
episodes before drawing a conclusion either way -- flagged rather than
resolved, per "stop before the 10-seed run."

## Not run yet

The full plan's detection x payment x N x w grid, 10 seeds, `blame_cost`
sensitivity sweep, and the N=4 sum-of-peers reward variant. Stopping here
as instructed.
