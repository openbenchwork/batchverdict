import random

import numpy as np
import pytest

from batchverdict.core import (
    accuracy_counts_for_schedule,
    accuracy_for_schedule,
    batch_sizes,
    deterministic_schedules,
    enumerate_partitions,
    exact_accuracy_bounds,
    exact_paired_difference_bounds,
    exhaustive_accuracy_bounds,
    interval_correct_table,
    schedule_from_batch_sizes,
    validate_schedule,
)


def _random_case(seed: int, n: int) -> tuple[list[float], list[float], list[int]]:
    rng = random.Random(seed)
    targets = [rng.randint(0, 1) for _ in range(n)]

    def preds() -> list[float]:
        out = []
        for _ in range(n):
            u = rng.random()
            if u < 0.25:
                out.append(rng.uniform(-2.5, -0.1))
            elif u < 0.35:
                out.append(rng.uniform(1.1, 2.5))
            else:
                out.append(rng.uniform(0.02, 0.98))
        return out

    return preds(), preds(), targets


def test_dp_matches_exhaustive_accuracy():
    for seed in range(25):
        n = 6 + (seed % 5)
        preds_a, _, targets = _random_case(seed, n)
        dp = exact_accuracy_bounds(preds_a, targets)
        ex = exhaustive_accuracy_bounds(preds_a, targets)
        assert (dp.min_correct, dp.max_correct) == (ex.min_correct, ex.max_correct)
        assert dp.min_accuracy == ex.min_accuracy
        assert dp.max_accuracy == ex.max_accuracy


def test_dp_matches_exhaustive_paired_difference():
    for seed in range(25):
        n = 6 + (seed % 5)
        preds_a, preds_b, targets = _random_case(1000 + seed, n)
        dp = exact_paired_difference_bounds(preds_a, preds_b, targets)
        ex = exhaustive_accuracy_bounds(preds_a, targets, preds_b=preds_b)
        assert (dp.min_diff_correct, dp.max_diff_correct) == (
            ex.min_diff_correct,
            ex.max_diff_correct,
        )
        assert dp.min_difference == ex.min_difference
        assert dp.max_difference == ex.max_difference


def test_extremal_schedules_are_legal_and_achieve_bounds():
    for seed in range(10):
        preds_a, preds_b, targets = _random_case(2000 + seed, 8 + seed % 4)
        n = len(targets)
        bounds_a = exact_accuracy_bounds(preds_a, targets)
        for schedule, expected in (
            (bounds_a.argmin_schedule, bounds_a.min_correct),
            (bounds_a.argmax_schedule, bounds_a.max_correct),
        ):
            validate_schedule(schedule, n)
            assert accuracy_counts_for_schedule(preds_a, targets, schedule) == (expected, n)
        bounds_paired = exact_paired_difference_bounds(preds_a, preds_b, targets)
        for schedule, expected_diff in (
            (bounds_paired.argmin_schedule, bounds_paired.min_diff_correct),
            (bounds_paired.argmax_schedule, bounds_paired.max_diff_correct),
        ):
            validate_schedule(schedule, n)
            correct_a, _ = accuracy_counts_for_schedule(preds_a, targets, schedule)
            correct_b, _ = accuracy_counts_for_schedule(preds_b, targets, schedule)
            assert correct_a - correct_b == expected_diff


def test_partition_enumeration_and_validation():
    for n in range(1, 8):
        partitions = list(enumerate_partitions(n))
        assert len(partitions) == 2 ** (n - 1)
        assert len(set(partitions)) == len(partitions)
        for schedule in partitions:
            assert validate_schedule(schedule, n) == schedule
    with pytest.raises(ValueError):
        validate_schedule([(0, 1), (2, 3)], 3)
    with pytest.raises(ValueError):
        validate_schedule([(0, 2)], 3)
    with pytest.raises(ValueError):
        validate_schedule([(0, 0), (0, 2)], 2)
    with pytest.raises(ValueError):
        validate_schedule([(0, 3)], 2)


def test_interval_table_and_threshold_edges():
    preds = [0.2, 0.2, -1.0]
    targets = [1, 1, 0]
    table = interval_correct_table(preds, targets)
    assert table[0, 3] == 3
    assert table[0, 1] + table[1, 2] + table[2, 3] == 1
    assert accuracy_for_schedule(preds, targets, [(0, 3)]) == 1.0
    assert accuracy_for_schedule(preds, targets, [(0, 1), (1, 2), (2, 3)]) == pytest.approx(1 / 3)

    # Raw 0.5 is not > 0.5 (predicts 0), but sigmoid(0.5) > 0.5 when another batch value triggers sigmoid.
    assert accuracy_for_schedule([0.5], [1], [(0, 1)]) == 0.0
    assert accuracy_for_schedule([0.5, -1.0], [1, 0], [(0, 2)]) == 1.0
    # p=0 is exactly at sigmoid midpoint and must remain class 0 after sigmoid.
    assert accuracy_for_schedule([0.0, -1.0], [0, 0], [(0, 2)]) == 1.0
    assert accuracy_for_schedule([0.0, -1.0], [0, 0], [(0, 1), (1, 2)]) == 1.0


def test_deterministic_schedules_are_distinct_and_legal():
    schedules = deterministic_schedules(8, count=20, seed=7)
    assert len(schedules) == 20
    assert len({batch_sizes(s) for s in schedules}) == 20
    for schedule in schedules:
        validate_schedule(schedule, 8)
    assert schedules == deterministic_schedules(8, count=20, seed=7)
    assert schedule_from_batch_sizes([2, 3, 3]) == ((0, 2), (2, 5), (5, 8))
    with pytest.raises(ValueError):
        deterministic_schedules(4, count=9)
    assert np.isfinite(exact_accuracy_bounds([0.1, 0.9], [0, 1]).accuracy_range)
