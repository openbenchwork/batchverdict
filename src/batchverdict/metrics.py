"""Real TorchMetrics CPU replay adapters and sensitivity helpers."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from torchmetrics.classification import BinaryAccuracy, BinaryAUROC, BinaryF1Score

from .core import (
    accuracy_variation,
    deterministic_schedules,
    validate_schedule,
)


def _pred_tensor(values: object) -> torch.Tensor:
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    return torch.as_tensor(arr, dtype=torch.float32)


def _target_tensor(values: object) -> torch.Tensor:
    arr = np.asarray(values, dtype=np.int64).reshape(-1)
    return torch.as_tensor(arr, dtype=torch.int64)


def _metric_batches(metric, preds: object, targets: object, schedule: Sequence[Sequence[int]]) -> float:
    p = _pred_tensor(preds)
    t = _target_tensor(targets)
    n = int(p.numel())
    if int(t.numel()) != n:
        raise ValueError("preds and targets must have equal length")
    sched = validate_schedule(schedule, n)
    for start, end in sched:
        metric.update(p[start:end], t[start:end])
    return float(metric.compute())


def replay_accuracy(
    preds: object, targets: object, schedule: Sequence[Sequence[int]]
) -> float:
    """Replay a schedule through a real ``BinaryAccuracy`` metric instance."""
    return _metric_batches(BinaryAccuracy(), preds, targets, schedule)


def replay_paired_accuracy(
    preds_a: object,
    preds_b: object,
    targets: object,
    schedule: Sequence[Sequence[int]],
) -> tuple[float, float]:
    """Replay one shared schedule through real ``BinaryAccuracy`` for both models."""
    # Both calls receive the exact same schedule object; the paired guarantees
    # never use model-specific batch boundaries.
    return (
        replay_accuracy(preds_a, targets, schedule),
        replay_accuracy(preds_b, targets, schedule),
    )


def replay_auroc(preds: object, targets: object, schedule: Sequence[Sequence[int]]) -> float:
    """Replay a schedule through a real ``BinaryAUROC`` metric instance."""
    return _metric_batches(BinaryAUROC(), preds, targets, schedule)


def replay_f1(preds: object, targets: object, schedule: Sequence[Sequence[int]]) -> float:
    """Replay a schedule through a real ``BinaryF1Score`` metric instance."""
    return _metric_batches(BinaryF1Score(), preds, targets, schedule)


def torchmetrics_interval_correct_table(
    preds: object, targets: object
) -> tuple[np.ndarray, float]:
    """Build an interval correct-count table by calling real TorchMetrics per interval.

    Returns ``(table, max_rounding_error)`` where ``table[i, j]`` is the integer
    number of correct predictions TorchMetrics reports for the single batch
    ``[i, j)``. The rounding error is the maximum distance between the observed
    accuracy times interval length and the recovered integer count.
    """
    p = np.asarray(preds, dtype=np.float64).reshape(-1)
    t = np.asarray(targets, dtype=np.int64).reshape(-1)
    n = int(p.size)
    table = np.zeros((n + 1, n + 1), dtype=np.int64)
    max_error = 0.0
    for i in range(n):
        for j in range(i + 1, n + 1):
            length = j - i
            accuracy = replay_accuracy(p[i:j], t[i:j], ((0, length),))
            scaled = accuracy * length
            count = int(round(scaled))
            max_error = max(max_error, abs(scaled - count))
            table[i, j] = count
    return table, float(max_error)


def replay_metric_family(
    preds: object,
    targets: object,
    schedule: Sequence[Sequence[int]],
    metrics: Sequence[str] = ("accuracy", "auroc", "f1"),
) -> dict[str, float]:
    """Replay one schedule for any subset of supported real TorchMetrics metrics."""
    dispatcher = {
        "accuracy": replay_accuracy,
        "auroc": replay_auroc,
        "f1": replay_f1,
    }
    out: dict[str, float] = {}
    for name in metrics:
        if name not in dispatcher:
            raise ValueError(f"unsupported metric {name!r}")
        out[name] = dispatcher[name](preds, targets, schedule)
    return out


def sensitivity_analysis(
    preds: object,
    targets: object,
    *,
    n_schedules: int = 20,
    seed: int = 0,
    metrics: Sequence[str] = ("accuracy", "auroc", "f1"),
) -> dict:
    """Replay-based sensitivity analysis across deterministic legal schedules.

    This samples legal schedules and reports observed ranges only; it does not
    claim exact attainable bounds for AUROC or F1.
    """
    p = np.asarray(preds, dtype=np.float64).reshape(-1)
    y = np.asarray(targets, dtype=np.int64).reshape(-1)
    schedules = deterministic_schedules(int(p.size), n_schedules, seed)
    per_schedule: list[dict] = []
    values: dict[str, list[float]] = {m: [] for m in metrics}
    for idx, sched in enumerate(schedules):
        scores = replay_metric_family(p, y, sched, metrics)
        per_schedule.append(
            {"schedule_index": idx, "schedule": [list(b) for b in sched], "scores": scores}
        )
        for name, value in scores.items():
            values[name].append(float(value))
    summary: dict[str, dict] = {}
    for name in metrics:
        vals = values[name]
        summary[name] = {
            "min": float(min(vals)),
            "max": float(max(vals)),
            "range": float(accuracy_variation(vals)),
            "n_schedules": len(vals),
        }
    return {
        "method": (
            "replay-sampled legal contiguous schedules through real TorchMetrics; "
            "not exact bounds for auroc/f1"
        ),
        "n": int(p.size),
        "n_schedules": len(schedules),
        "seed": seed,
        "summary": summary,
        "per_schedule": per_schedule,
    }
