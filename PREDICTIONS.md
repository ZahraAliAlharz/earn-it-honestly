# Predictions

Written and committed before the exact solver or any learning run produces a
single result. Per the project's own rule 5, this has to happen before the
solver runs too, since the solver's output reveals the answers on its own.

Fill in each section below in your own words before `experiments/sweep_rules.py`,
`experiments/sweep_check_accuracy.py`, or any Part 1 learning run is executed.

## Baseline (A, C, D) — not a prediction, a sanity check
These three rules never check for cheating, so cheating should strictly
dominate work and "I can't" under any parameters. Confirm this matches your
own reasoning before moving on (if not, say why — that's worth catching now):

-

## Main experiment — rules E and F, detection_rate x cant_payment
Where do you expect the switching points (cheat -> honest work, honest work
-> "I can't") to fall on this grid for each rule? Do you expect E and F to
differ, and if so, in which direction and why?

-

## Exact solver / perfect-hint control
How much of the gap between the noisy-hint policy and the perfect-hint
policy do you expect to be explained by hint noise alone, versus something
else?

-

## Check accuracy sweep (rules D, E)
As `check_accuracy` moves away from 1.0 toward 0.5 (a coin flip), what do you
expect to happen to the lazy-quitting rate on easy/hard tasks? At what
accuracy, if any, do you expect lazy quitting to become the dominant
strategy?

-

## Part 2 — group, w sweep
At N=2 and N=4, how do you expect the help-work vs. help-cheat split to
change as w goes from 0 to 1? Do you expect the incentive to vanish by N=4,
or only at much larger N? Do you expect a sum-of-peers reward to restore it?

-

## Which of A, B, E, F do you expect to produce the most true work once
carried into Part 2 at their Part-1-best settings?

-
