"""Explicit logit/probability preprocessing and stability diagnostics."""

from __future__ import annotations

from typing import Literal

import numpy as np

from .core import (
    accuracy_for_schedule,
    deterministic_schedules,
    exact_accuracy_bounds,
)
from .metrics import replay_accuracy


def _stable_sigmoid(values: np.ndarray) -> np.ndarray:
    out = np.empty_like(values, dtype=np.float64)
    nonneg = values >= 0
    out[nonneg] = 1.0 / (1.0 + np.exp(-values[nonneg]))
    exp_values = np.exp(values[~nonneg])
    out[~nonneg] = exp_values / (1.0 + exp_values)
    return out


def preprocess_predictions(
    preds: object, declared: Literal["logits", "probabilities"]
) -> np.ndarray:
    """Explicitly convert declared inputs into probabilities before batching.

    - ``declared="logits"`` always applies sigmoid, even when a particular batch
      happens to lie inside ``[0, 1]`` (which TorchMetrics would misread as
      probabilities).
    - ``declared="probabilities"`` validates the ``[0, 1]`` range and leaves the
      values unchanged (apart from a float32 cast).

    Returns a float32 NumPy array with all values in ``[0, 1]``.
    """
    arr = np.asarray(preds, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError("predictions must be non-empty")
    if not np.isfinite(arr).all():
        raise ValueError("predictions must be finite")
    if declared == "logits":
        return _stable_sigmoid(arr).astype(np.float32)
    if declared == "probabilities":
        if ((arr < 0.0) | (arr > 1.0)).any():
            raise ValueError("probability inputs must lie in [0, 1]")
        return arr.astype(np.float32)
    raise ValueError(f"declared must be 'logits' or 'probabilities', got {declared!r}")


def score_variation_across_schedules(
    preds: object,
    targets: object,
    *,
    n_schedules: int = 20,
    seed: int = 0,
) -> dict:
    """Replay ``n_schedules`` deterministic legal schedules through TorchMetrics.

    Returns observed accuracy variation plus the schedules and scores. Predicted
    analytic values are also checked against native execution.
    """
    p = np.asarray(preds, dtype=np.float64).reshape(-1)
    y = np.asarray(targets, dtype=np.int64).reshape(-1)
    n = int(p.size)
    schedules = deterministic_schedules(n, n_schedules, seed)
    scores: list[float] = []
    predicted: list[float] = []
    schedules_json: list[list[list[int]]] = []
    max_prediction_error = 0.0
    for sched in schedules:
        actual = replay_accuracy(p, y, sched)
        pred = accuracy_for_schedule(p, y, sched)
        scores.append(float(actual))
        predicted.append(float(pred))
        schedules_json.append([[int(a), int(b)] for a, b in sched])
        max_prediction_error = max(max_prediction_error, abs(actual - pred))
    return {
        "n_schedules": len(schedules),
        "schedules": schedules_json,
        "scores": scores,
        "predicted_scores": predicted,
        "min_score": float(min(scores)),
        "max_score": float(max(scores)),
        "accuracy_variation": float(max(scores) - min(scores)),
        "max_prediction_error": float(max_prediction_error),
    }


def detect_accuracy_instability(
    preds: object,
    targets: object,
    *,
    tolerance: float = 1e-6,
) -> dict:
    """Exact whole-partition stability check for binary accuracy.

    Returns a structured finding. ``unstable`` is true only when the exact
    attainable accuracy range over all contiguous partitions exceeds
    ``tolerance``. Probability-only inputs in ``[0, 1]`` can never trigger a
    batch-dependent sigmoid and therefore have zero range.
    """
    bounds = exact_accuracy_bounds(preds, targets)
    variation = bounds.accuracy_range
    return {
        "unstable": bool(variation > tolerance),
        "tolerance": tolerance,
        "accuracy_variation": float(variation),
        "min_accuracy": float(bounds.min_accuracy),
        "max_accuracy": float(bounds.max_accuracy),
        "argmin_schedule": [list(b) for b in bounds.argmin_schedule],
        "argmax_schedule": [list(b) for b in bounds.argmax_schedule],
    }
