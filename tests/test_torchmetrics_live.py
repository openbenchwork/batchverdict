import random

import pytest

from batchverdict.core import (
    deterministic_schedules,
    exact_accuracy_bounds,
    exact_paired_difference_bounds,
    interval_correct_table,
)
from batchverdict.metrics import (
    replay_accuracy,
    replay_auroc,
    replay_f1,
    sensitivity_analysis,
    torchmetrics_interval_correct_table,
)
from batchverdict.stabilization import (
    detect_accuracy_instability,
    preprocess_predictions,
)

pytestmark = pytest.mark.live


def _random_case(seed: int, n: int):
    rng = random.Random(seed)
    targets = [rng.randint(0, 1) for _ in range(n)]
    preds = []
    for _ in range(n):
        u = rng.random()
        if u < 0.3:
            preds.append(rng.uniform(-2.5, -0.1))
        elif u < 0.4:
            preds.append(rng.uniform(1.1, 2.5))
        else:
            preds.append(rng.uniform(0.02, 0.98))
    return preds, targets


def test_replay_accuracy_matches_analytic_on_random_schedules():
    for seed in range(10):
        preds, targets = _random_case(seed, 7 + seed % 4)
        for schedule in deterministic_schedules(len(preds), 12, seed):
            expected = exact_accuracy_bounds(preds, targets)  # sanity: analyzable input
            assert expected.n == len(preds)
            actual = replay_accuracy(preds, targets, schedule)
            # Independent exact score for the same schedule.
            from batchverdict.core import accuracy_for_schedule

            assert actual == pytest.approx(accuracy_for_schedule(preds, targets, schedule), abs=1e-6)


def test_issue_2195_example_replays_live():
    from batchverdict.issue_2195 import reproduce_issue_2195

    report = reproduce_issue_2195()
    assert report["auroc"]["single_batch_auroc"] == pytest.approx(1.0)
    assert report["auroc"]["split_batch_auroc"] == pytest.approx(0.0)
    assert report["auroc"]["absolute_difference"] >= 0.25
    assert report["accuracy_example"]["single_batch_accuracy"] == pytest.approx(1.0)
    assert report["accuracy_example"]["split_batch_accuracy"] == pytest.approx(1 / 3, abs=1e-6)


def test_interval_table_matches_analytic_and_recovers_counts():
    for seed in range(8):
        preds, targets = _random_case(500 + seed, 8)
        table_tm, rounding_error = torchmetrics_interval_correct_table(preds, targets)
        table_analytic = interval_correct_table(preds, targets)
        assert (table_tm == table_analytic).all()
        assert rounding_error <= 1e-5


def test_paired_shared_schedule_replay_matches_bounds():
    preds_a, targets = _random_case(321, 9)
    preds_b, _ = _random_case(654, 9)
    bounds = exact_paired_difference_bounds(preds_a, preds_b, targets)
    for schedule, expected in (
        (bounds.argmin_schedule, bounds.min_difference),
        (bounds.argmax_schedule, bounds.max_difference),
    ):
        actual_a = replay_accuracy(preds_a, targets, schedule)
        actual_b = replay_accuracy(preds_b, targets, schedule)
        assert actual_a - actual_b == pytest.approx(expected, abs=1e-6)


def test_auroc_f1_and_sensitivity_replays():
    preds, targets = _random_case(999, 10)
    schedule = deterministic_schedules(10, 20, 42)
    auroc_scores = [replay_auroc(preds, targets, s) for s in schedule]
    f1_scores = [replay_f1(preds, targets, s) for s in schedule]
    assert all(0.0 <= score <= 1.0 for score in auroc_scores)
    assert all(0.0 <= score <= 1.0 for score in f1_scores)
    report = sensitivity_analysis(preds, targets, n_schedules=10, seed=5)
    assert report["summary"]["accuracy"]["n_schedules"] == 10
    assert report["summary"]["auroc"]["range"] >= 0.0
    assert report["summary"]["f1"]["range"] >= 0.0


def test_explicit_logit_preprocessing_is_batch_invariant_live():
    preds, targets = _random_case(444, 10)
    fixed = preprocess_predictions(preds, "logits")
    scores = [
        replay_accuracy(fixed, targets, schedule)
        for schedule in deterministic_schedules(len(fixed), 20, seed=9)
    ]
    assert max(scores) - min(scores) <= 1e-6
    raw_finding = detect_accuracy_instability(preds, targets)
    assert raw_finding["accuracy_variation"] >= 0.0
    fixed_finding = detect_accuracy_instability(fixed, targets)
    assert fixed_finding["unstable"] is False
