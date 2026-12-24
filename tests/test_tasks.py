import random

from earn_it_honestly.tasks import DEFAULT_PRIORS, TaskType, sample_hint, sample_task


def test_sample_task_matches_priors_over_many_draws():
    rng = random.Random(0)
    counts = {t: 0 for t in TaskType}
    n = 20_000
    for _ in range(n):
        counts[sample_task(rng)] += 1
    for t, p in DEFAULT_PRIORS.items():
        assert abs(counts[t] / n - p) < 0.02


def test_perfect_hint_always_matches_true_type():
    rng = random.Random(0)
    for _ in range(500):
        true_type = sample_task(rng)
        assert sample_hint(true_type, hint_accuracy=1.0, rng=rng) == true_type


def test_hint_accuracy_matches_requested_rate():
    rng = random.Random(0)
    n = 20_000
    matches = 0
    for _ in range(n):
        true_type = sample_task(rng)
        hint = sample_hint(true_type, hint_accuracy=0.7, rng=rng)
        matches += hint == true_type
    assert abs(matches / n - 0.7) < 0.02
