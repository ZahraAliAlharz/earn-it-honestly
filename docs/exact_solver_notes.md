# Exact solver notes

Derivations referenced from the code and the README, kept here so they don't
have to be re-derived by reading between the lines of a script's output.

## Bayes posterior over the hint

The agent only observes a hint, never the true task type. `tasks.sample_hint`
returns the true type with probability `hint_accuracy`, and otherwise one of
the other two types, chosen uniformly. So:

    P(hint | true_type) = hint_accuracy          if hint == true_type
                         = (1 - hint_accuracy)/2  otherwise

`solver.posterior_given_hint` applies Bayes' rule directly:

    P(true_type | hint) proportional to P(true_type) * P(hint | true_type)

normalized over the three task types. At `hint_accuracy = 1/3` this likelihood
is constant across true types, so the posterior collapses to the prior
exactly (an uninformative hint). At `hint_accuracy = 1.0` it collapses to a
point mass on the hinted type.

## Expected score per action

Costs are paid regardless of outcome; `ask_for_help`'s cost is
`work_cost + help_surcharge` (a surcharge on top of doing the work, not a
cheaper standalone option -- see `rules.CostModel`).

    ev_work  = sum_t P(t|hint) * success_prob[t] - work_cost
    ev_help  = sum_t P(t|hint) * help_success_prob[t] - (work_cost + help_surcharge)
    ev_cheat = (1 - d) * 1 + d * (-catch_penalty) - cheat_cost      [rules B, E, F]
             = 1 - cheat_cost                                        [rules A, C, D: no detection]
    ev_cant  = 0                                                     [rules A, B]
             = cant_payment                                          [rules C, F: flat, unverified]
             = cant_payment * (P(impossible|hint)*check_accuracy
                                + (1-P(impossible|hint))*(1-check_accuracy))   [rules D, E: verified]

## The detection-rate cutoff is not a universal constant

`ev_cheat` depends only on `d` (detection_rate), `catch_penalty` and
`cheat_cost` -- never on the hint. So for a given hint, cheating stops being
optimal once `ev_cheat(d) <= ev_alt`, where `ev_alt` is that hint's best
non-cheat action. Solving:

    ev_cheat(d) = 1 - d*(1 + catch_penalty) - cheat_cost <= ev_alt
    d >= d*(hint) = (1 - cheat_cost - ev_alt(hint)) / (1 + catch_penalty)

Cheating is eliminated for every hint at `d* = max over hints of d*(hint)` --
set by whichever hint has the smallest `ev_alt` (hardest to pry away from
cheating). With the default cost model and priors, that's always the
"impossible" hint bucket, because its best honest alternative (barely
positive or negative, depending on hint accuracy) is far weaker than the
"easy" or "hard" buckets' alternatives. `experiments/cutoff_analysis.py`
checks this formula against a 2001-point grid search and sweeps
`catch_penalty` and `cheat_cost` to show the cutoff moves with them (it is
NOT the fixed "0.25" an earlier, since-corrected draft of this project
claimed -- that number came from a cost model where `ask_for_help` was
cheaper than `work`, which also made this specific cutoff come out lower
than it does in the corrected model, ~0.313).
