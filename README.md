# earn-it-honestly

**Status: scaffolding built, blocked on `PREDICTIONS.md`.** No experiment has
been run yet — see "How to run" below for what's gated and why.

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
proved in `tests/test_solver.py`, not something left to a sweep. The main
Part 1 experiment sweeps detection rate x "I can't" payment for E and F only.

## Main plot

_Pending — this section is written after Part 1's results exist and have
been explained, per the project's own rules._

## Findings

_Pending._

## Limitations

_Pending._

## How to run

```bash
pip install -e ".[dev]"
pytest -q          # mechanics + the A/C/D baseline proof — safe to run any time
```

The experiments below are gated on `PREDICTIONS.md` being filled in and
committed first, because running them reveals the answer:

```bash
python experiments/sweep_rules.py            # Part 1 main experiment (E, F heatmaps)
```

## Built with

Built with [Claude Code](https://claude.com/claude-code).
