"""Exact batch-partition optimization for TorchMetrics binary accuracy.

TorchMetrics 1.8.2 applies ``normalize_logits_if_needed`` independently inside
each ``update`` call. For a batch of floating-point predictions, if *any* value
in that batch lies outside ``[0, 1]``, the whole batch is passed through a
sigmoid before thresholding at 0.5. Otherwise raw values are thresholded at
0.5. Consequently the predicted class of a sample can depend on which other
samples share its contiguous batch.

This module models that rule exactly for binary accuracy and computes exact
minimum/maximum scores and paired accuracy differences over all contiguous
batch partitions with O(n^2) dynamic programming.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

Schedule = tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class AccuracyBounds:
    """Exact attainable binary-accuracy bounds for one model."""

    n: int
    min_correct: int
    max_correct: int
    min_accuracy: float
    max_accuracy: float
    argmin_schedule: Schedule
    argmax_schedule: Schedule

    @property
    def accuracy_range(self) -> float:
        return self.max_accuracy - self.min_accuracy


@dataclass(frozen=True)
class PairedDifferenceBounds:
    """Exact attainable bounds for accuracy(A) - accuracy(B) on a shared schedule."""

    n: int
    min_diff_correct: int
    max_diff_correct: int
    min_difference: float
    max_difference: float
    argmin_schedule: Schedule
    argmax_schedule: Schedule

    @property
    def difference_range(self) -> float:
        return self.max_difference - self.min_difference


def _as_vectors(preds: object, targets: object) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(preds, dtype=np.float64).reshape(-1)
    y = np.asarray(targets).reshape(-1)
    if p.size == 0:
        raise ValueError("predictions must be non-empty")
    if p.size != y.size:
        raise ValueError(f"preds and targets must have equal length, got {p.size} and {y.size}")
    if not np.isfinite(p).all():
        raise ValueError("predictions must be finite")
    if not np.isfinite(y.astype(np.float64)).all():
        raise ValueError("targets must be finite")
    y_int = y.astype(np.int64)
    if not np.isin(y_int, (0, 1)).all() or not np.array_equal(y_int.astype(np.float64), y.astype(np.float64)):
        raise ValueError("targets must contain only integer labels 0 or 1")
    return p, y_int


def validate_schedule(schedule: Sequence[Sequence[int]], n: int) -> Schedule:
    """Validate a contiguous, non-empty, ordered partition of ``range(n)``."""
    if n <= 0:
        raise ValueError("n must be positive")
    parsed: list[tuple[int, int]] = []
    cursor = 0
    for batch in schedule:
        if len(batch) != 2:
            raise ValueError("each batch must be a (start, end) pair")
        start, end = int(batch[0]), int(batch[1])
        if start != cursor:
            raise ValueError(f"schedule is not contiguous from index {cursor}: got ({start}, {end})")
        if end <= start:
            raise ValueError(f"empty or reversed batch ({start}, {end})")
        if end > n:
            raise ValueError(f"batch end {end} exceeds n={n}")
        parsed.append((start, end))
        cursor = end
    if cursor != n:
        raise ValueError(f"schedule ends at {cursor}, expected n={n}")
    return tuple(parsed)


def enumerate_partitions(n: int) -> Iterable[Schedule]:
    """Yield every contiguous partition of ``n`` samples (2**(n-1) schedules)."""
    if n <= 0:
        raise ValueError("n must be positive")
    if n > 24:
        raise ValueError("exhaustive enumeration is bounded to n <= 24")
    for mask in range(1 << (n - 1)):
        cuts = [0]
        for i in range(n - 1):
            if (mask >> i) & 1:
                cuts.append(i + 1)
        cuts.append(n)
        yield tuple((cuts[k], cuts[k + 1]) for k in range(len(cuts) - 1))


def schedule_from_batch_sizes(sizes: Sequence[int]) -> Schedule:
    """Build a schedule from positive batch sizes."""
    if not sizes or any(int(s) <= 0 for s in sizes):
        raise ValueError("batch sizes must be positive")
    out: list[tuple[int, int]] = []
    cursor = 0
    for s in sizes:
        out.append((cursor, cursor + int(s)))
        cursor += int(s)
    return tuple(out)


def batch_sizes(schedule: Schedule) -> tuple[int, ...]:
    return tuple(end - start for start, end in schedule)


def correctness_modes(preds: object, targets: object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return per-sample correctness without/with sigmoid and out-of-range flags.

    For a non-triggered batch TorchMetrics thresholds raw ``p > 0.5``. For a
    triggered batch (any value outside [0, 1]) it thresholds
    ``sigmoid(p) > 0.5``. For finite values away from the extreme float32
    rounding boundary, ``sigmoid(p) > 0.5`` is equivalent to ``p > 0``.
    """
    p, y = _as_vectors(preds, targets)
    raw_pred = (p > 0.5).astype(np.int64)
    sig_pred = (p > 0.0).astype(np.int64)
    raw_correct = (raw_pred == y).astype(np.int64)
    sig_correct = (sig_pred == y).astype(np.int64)
    triggers = ((p < 0.0) | (p > 1.0)).astype(np.int64)
    return raw_correct, sig_correct, triggers


def _prefix_sums(preds: object, targets: object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw_correct, sig_correct, triggers = correctness_modes(preds, targets)
    raw_pref = np.concatenate(([0], np.cumsum(raw_correct, dtype=np.int64)))
    sig_pref = np.concatenate(([0], np.cumsum(sig_correct, dtype=np.int64)))
    trig_pref = np.concatenate(([0], np.cumsum(triggers, dtype=np.int64)))
    return raw_pref, sig_pref, trig_pref


def _interval_count(
    i: int,
    j: int,
    raw_pref: np.ndarray,
    sig_pref: np.ndarray,
    trig_pref: np.ndarray,
) -> int:
    if trig_pref[j] - trig_pref[i] > 0:
        return int(sig_pref[j] - sig_pref[i])
    return int(raw_pref[j] - raw_pref[i])


def interval_correct_table(preds: object, targets: object) -> np.ndarray:
    """Table ``table[i, j]`` of correct counts for batch ``[i, j)`` (i < j)."""
    p, y = _as_vectors(preds, targets)
    n = p.size
    raw_pref, sig_pref, trig_pref = _prefix_sums(p, y)
    table = np.zeros((n + 1, n + 1), dtype=np.int64)
    for i in range(n):
        for j in range(i + 1, n + 1):
            table[i, j] = _interval_count(i, j, raw_pref, sig_pref, trig_pref)
    return table


def accuracy_for_schedule(preds: object, targets: object, schedule: Sequence[Sequence[int]]) -> float:
    """Exact accuracy for a schedule using the analytic TorchMetrics batch rule."""
    correct, _ = accuracy_counts_for_schedule(preds, targets, schedule)
    return correct / len(_as_vectors(preds, targets)[1])


def accuracy_counts_for_schedule(
    preds: object, targets: object, schedule: Sequence[Sequence[int]]
) -> tuple[int, int]:
    """Return ``(correct_count, n)`` for a validated schedule."""
    p, y = _as_vectors(preds, targets)
    n = p.size
    sched = validate_schedule(schedule, n)
    table = interval_correct_table(p, y)
    correct = sum(int(table[start, end]) for start, end in sched)
    return correct, n


def exact_accuracy_bounds(preds: object, targets: object) -> AccuracyBounds:
    """Exact min/max binary accuracy over all contiguous batch partitions."""
    p, y = _as_vectors(preds, targets)
    n = p.size
    raw_pref, sig_pref, trig_pref = _prefix_sums(p, y)

    min_val = [0] * (n + 1)
    max_val = [0] * (n + 1)
    min_prev = [-1] * (n + 1)
    max_prev = [-1] * (n + 1)
    for j in range(1, n + 1):
        best_min: int | None = None
        best_max: int | None = None
        best_min_i = -1
        best_max_i = -1
        for i in range(j):
            contribution = _interval_count(i, j, raw_pref, sig_pref, trig_pref)
            cand_min = min_val[i] + contribution
            if best_min is None or cand_min < best_min:
                best_min = cand_min
                best_min_i = i
            cand_max = max_val[i] + contribution
            if best_max is None or cand_max > best_max:
                best_max = cand_max
                best_max_i = i
        min_val[j] = int(best_min)  # type: ignore[arg-type]
        max_val[j] = int(best_max)  # type: ignore[arg-type]
        min_prev[j] = best_min_i
        max_prev[j] = best_max_i

    def reconstruct(prev: list[int]) -> Schedule:
        cuts = [n]
        while cuts[-1] > 0:
            cuts.append(prev[cuts[-1]])
        cuts.reverse()
        return tuple((cuts[k], cuts[k + 1]) for k in range(len(cuts) - 1))

    return AccuracyBounds(
        n=n,
        min_correct=min_val[n],
        max_correct=max_val[n],
        min_accuracy=min_val[n] / n,
        max_accuracy=max_val[n] / n,
        argmin_schedule=reconstruct(min_prev),
        argmax_schedule=reconstruct(max_prev),
    )


def exact_paired_difference_bounds(
    preds_a: object, preds_b: object, targets: object
) -> PairedDifferenceBounds:
    """Exact min/max accuracy(A) - accuracy(B) when both share one schedule."""
    pa, y = _as_vectors(preds_a, targets)
    pb, y_b = _as_vectors(preds_b, targets)
    if pa.size != pb.size or y.size != y_b.size:
        raise ValueError("both models and targets must have equal length")
    n = y.size
    raw_a, sig_a, trig_a = _prefix_sums(pa, y)
    raw_b, sig_b, trig_b = _prefix_sums(pb, y)

    def diff_interval(i: int, j: int) -> int:
        ca = _interval_count(i, j, raw_a, sig_a, trig_a)
        cb = _interval_count(i, j, raw_b, sig_b, trig_b)
        return ca - cb

    min_val = [0] * (n + 1)
    max_val = [0] * (n + 1)
    min_prev = [-1] * (n + 1)
    max_prev = [-1] * (n + 1)
    for j in range(1, n + 1):
        best_min: int | None = None
        best_max: int | None = None
        best_min_i = -1
        best_max_i = -1
        for i in range(j):
            contribution = diff_interval(i, j)
            cand_min = min_val[i] + contribution
            if best_min is None or cand_min < best_min:
                best_min = cand_min
                best_min_i = i
            cand_max = max_val[i] + contribution
            if best_max is None or cand_max > best_max:
                best_max = cand_max
                best_max_i = i
        min_val[j] = int(best_min)  # type: ignore[arg-type]
        max_val[j] = int(best_max)  # type: ignore[arg-type]
        min_prev[j] = best_min_i
        max_prev[j] = best_max_i

    def reconstruct(prev: list[int]) -> Schedule:
        cuts = [n]
        while cuts[-1] > 0:
            cuts.append(prev[cuts[-1]])
        cuts.reverse()
        return tuple((cuts[k], cuts[k + 1]) for k in range(len(cuts) - 1))

    return PairedDifferenceBounds(
        n=n,
        min_diff_correct=min_val[n],
        max_diff_correct=max_val[n],
        min_difference=min_val[n] / n,
        max_difference=max_val[n] / n,
        argmin_schedule=reconstruct(min_prev),
        argmax_schedule=reconstruct(max_prev),
    )


@dataclass(frozen=True)
class ExhaustiveBounds:
    partitions_checked: int
    min_correct: int
    max_correct: int
    min_accuracy: float
    max_accuracy: float
    argmin_schedule: Schedule
    argmax_schedule: Schedule
    min_diff_correct: int | None = None
    max_diff_correct: int | None = None
    min_difference: float | None = None
    max_difference: float | None = None
    argmin_diff_schedule: Schedule | None = None
    argmax_diff_schedule: Schedule | None = None


def exhaustive_accuracy_bounds(
    preds: object,
    targets: object,
    *,
    preds_b: object | None = None,
    interval_table_a: np.ndarray | None = None,
    interval_table_b: np.ndarray | None = None,
) -> ExhaustiveBounds:
    """Enumerate every contiguous partition and return exact min/max values.

    Optional interval tables (for example those computed from real TorchMetrics
    calls per interval) can be supplied to evaluate the enumeration against
    native metric behavior rather than the analytic rule.
    """
    p, y = _as_vectors(preds, targets)
    n = p.size
    if preds_b is not None:
        pb, _ = _as_vectors(preds_b, targets)
        if pb.size != n:
            raise ValueError("paired predictions must have the same length")
    else:
        pb = None
    table_a = interval_correct_table(p, y) if interval_table_a is None else np.asarray(interval_table_a)
    if table_a.shape != (n + 1, n + 1):
        raise ValueError("invalid interval table shape for model A")
    table_b = None
    if pb is not None:
        table_b = interval_correct_table(pb, y) if interval_table_b is None else np.asarray(interval_table_b)
        if table_b.shape != (n + 1, n + 1):
            raise ValueError("invalid interval table shape for model B")

    min_c: int | None = None
    max_c: int | None = None
    min_sched: Schedule | None = None
    max_sched: Schedule | None = None
    min_d: int | None = None
    max_d: int | None = None
    min_dsched: Schedule | None = None
    max_dsched: Schedule | None = None
    partitions = 0
    for sched in enumerate_partitions(n):
        partitions += 1
        total_a = sum(int(table_a[i, j]) for i, j in sched)
        if min_c is None or total_a < min_c:
            min_c = total_a
            min_sched = sched
        if max_c is None or total_a > max_c:
            max_c = total_a
            max_sched = sched
        if table_b is not None:
            total_b = sum(int(table_b[i, j]) for i, j in sched)
            d = total_a - total_b
            if min_d is None or d < min_d:
                min_d = d
                min_dsched = sched
            if max_d is None or d > max_d:
                max_d = d
                max_dsched = sched

    assert min_c is not None and max_c is not None and min_sched is not None and max_sched is not None
    return ExhaustiveBounds(
        partitions_checked=partitions,
        min_correct=min_c,
        max_correct=max_c,
        min_accuracy=min_c / n,
        max_accuracy=max_c / n,
        argmin_schedule=min_sched,
        argmax_schedule=max_sched,
        min_diff_correct=min_d,
        max_diff_correct=max_d,
        min_difference=None if min_d is None else min_d / n,
        max_difference=None if max_d is None else max_d / n,
        argmin_diff_schedule=min_dsched,
        argmax_diff_schedule=max_dsched,
    )


def deterministic_schedules(n: int, count: int = 20, seed: int = 0) -> list[Schedule]:
    """Return ``count`` deterministic distinct legal contiguous schedules.

    Canonical schedules (one batch, singleton batches, fixed-size chunks) come
    first, followed by seeded random cut patterns.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if count <= 0:
        return []
    total = 1 << (n - 1)
    if count > total:
        raise ValueError(f"n={n} has only {total} contiguous partitions, cannot return {count}")
    out: list[Schedule] = []
    seen: set[tuple[int, ...]] = set()

    def add_batch_sizes(sizes: Sequence[int]) -> None:
        sched = schedule_from_batch_sizes(sizes)
        key = batch_sizes(sched)
        if key not in seen:
            seen.add(key)
            out.append(sched)

    add_batch_sizes([n])
    add_batch_sizes([1] * n)
    for size in (2, 3, 4, 5):
        if size >= n:
            continue
        sizes = [size] * (n // size)
        if n % size:
            sizes.append(n % size)
        add_batch_sizes(sizes)
    rng = __import__("random").Random(seed)
    masks = list(range(total))
    rng.shuffle(masks)
    for mask in masks:
        if len(out) >= count:
            break
        sizes: list[int] = []
        run = 1
        for bit in range(n - 1):
            if (mask >> bit) & 1:
                sizes.append(run)
                run = 1
            else:
                run += 1
        sizes.append(run)
        add_batch_sizes(sizes)
    if len(out) < count:
        raise ValueError("could not produce enough distinct schedules")
    return out[:count]


def accuracy_variation(scores: Iterable[float]) -> float:
    values = list(scores)
    if not values:
        raise ValueError("scores must be non-empty")
    return float(max(values) - min(values))
