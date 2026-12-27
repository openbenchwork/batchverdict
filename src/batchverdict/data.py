"""CSV input/output and deterministic synthetic evaluation fixtures."""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Sequence

import numpy as np

BOUNDS_SEED = 20261227
REPLAY_SEED = 555001
STABILIZATION_LOGIT_SEED = 900001
STABILIZATION_PROBABILITY_SEED = 950001


def load_csv(
    path: str | Path,
    *,
    label_col: str | None = None,
    pred_cols: Sequence[str] | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Load a headered CSV containing labels and one or more prediction columns."""
    path = Path(path)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("CSV must have a header row")
        fields = list(reader.fieldnames)
        if label_col is None:
            for candidate in ("label", "target", "y"):
                if candidate in fields:
                    label_col = candidate
                    break
            else:
                label_col = fields[0]
        if label_col not in fields:
            raise ValueError(f"label column {label_col!r} not found in {fields}")
        if pred_cols is None:
            pred_cols = [f for f in fields if f != label_col]
        if not pred_cols:
            raise ValueError("at least one prediction column is required")
        for col in pred_cols:
            if col not in fields:
                raise ValueError(f"prediction column {col!r} not found in {fields}")
        labels: list[int] = []
        pred_values: dict[str, list[float]] = {col: [] for col in pred_cols}
        for row_number, row in enumerate(reader, start=2):
            try:
                label_val = float(row[label_col])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid label at row {row_number}") from exc
            if label_val not in (0.0, 1.0):
                raise ValueError(f"label must be 0 or 1 at row {row_number}, got {row[label_col]!r}")
            labels.append(int(label_val))
            for col in pred_cols:
                try:
                    pred_values[col].append(float(row[col]))
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"invalid prediction in column {col!r} at row {row_number}") from exc
    if not labels:
        raise ValueError("CSV contains no data rows")
    return (
        np.asarray(labels, dtype=np.int64),
        {col: np.asarray(vals, dtype=np.float64) for col, vals in pred_values.items()},
    )


def write_csv(
    path: str | Path,
    labels: Sequence[int],
    pred_columns: dict[str, Sequence[float]],
) -> None:
    """Write labels and prediction columns to a headered CSV."""
    if not pred_columns:
        raise ValueError("at least one prediction column is required")
    names = list(pred_columns)
    lengths = {len(labels)} | {len(pred_columns[name]) for name in names}
    if len(lengths) != 1:
        raise ValueError("labels and prediction columns must have equal length")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["label", *names])
        for i, label in enumerate(labels):
            writer.writerow([int(label), *[repr(float(pred_columns[name][i])) for name in names]])


def _sample_prediction(rng: random.Random, out_of_range_prob: float) -> float:
    u = rng.random()
    if u < out_of_range_prob:
        if rng.random() < 0.5:
            return rng.uniform(-2.5, -0.1)
        return rng.uniform(1.1, 2.5)
    u2 = rng.random()
    if u2 < 0.65:
        # Below 0.5 raw, above 0.5 after sigmoid: flippable by batch boundaries.
        return rng.uniform(0.02, 0.48)
    return rng.uniform(0.52, 0.98)


def synthetic_bounds_datasets(
    count: int = 100, seed: int = BOUNDS_SEED
) -> list[dict]:
    """Deterministic paired datasets with n in 6..12 for DP vs exhaustive tests."""
    datasets: list[dict] = []
    for index in range(count):
        dataset_seed = seed + index
        rng = random.Random(dataset_seed)
        n = 6 + (index % 7)
        targets = [rng.randint(0, 1) for _ in range(n)]
        out_prob = (0.10, 0.28, 0.40)[index % 3]
        preds_a = [_sample_prediction(rng, out_prob) for _ in range(n)]
        preds_b = [_sample_prediction(rng, out_prob) for _ in range(n)]
        datasets.append(
            {
                "id": index,
                "seed": dataset_seed,
                "n": n,
                "targets": targets,
                "preds_a": preds_a,
                "preds_b": preds_b,
            }
        )
    return datasets


def synthetic_replay_datasets(
    count: int = 100, seed: int = REPLAY_SEED
) -> list[dict]:
    """Deterministic datasets distinct from the bounds suite for native replay."""
    datasets: list[dict] = []
    for index in range(count):
        dataset_seed = seed + index
        rng = random.Random(dataset_seed)
        n = 6 + ((index + 3) % 7)
        targets = [rng.randint(0, 1) for _ in range(n)]
        # Ensure at least one out-of-range value and one in-range value so the
        # partition decision is genuinely exercised.
        preds = [_sample_prediction(rng, 0.30) for _ in range(n)]
        preds[0] = rng.uniform(-2.0, -0.2)
        preds[-1] = rng.uniform(0.05, 0.45)
        rng.shuffle(preds)
        datasets.append(
            {
                "id": index,
                "seed": dataset_seed,
                "n": n,
                "targets": targets,
                "preds": preds,
            }
        )
    return datasets


def synthetic_declared_logit_cases(
    count: int = 100, seed: int = STABILIZATION_LOGIT_SEED
) -> list[dict]:
    """Deterministic declared-logit cases (including values already in [0,1])."""
    cases: list[dict] = []
    for index in range(count):
        case_seed = seed + index
        rng = random.Random(case_seed)
        n = rng.randint(8, 12)
        targets = [rng.randint(0, 1) for _ in range(n)]
        preds: list[float] = []
        for _ in range(n):
            u = rng.random()
            if u < 0.55:
                preds.append(rng.uniform(0.05, 0.45))
            elif u < 0.75:
                preds.append(rng.uniform(-2.5, -0.15))
            else:
                preds.append(rng.uniform(1.15, 2.5))
        # Guarantee at least one in-range and one out-of-range declared logit.
        preds[0] = rng.uniform(0.05, 0.45)
        preds[1] = rng.choice([rng.uniform(-2.0, -0.2), rng.uniform(1.1, 2.0)])
        rng.shuffle(preds)
        cases.append(
            {
                "id": index,
                "seed": case_seed,
                "n": n,
                "targets": targets,
                "preds": preds,
            }
        )
    return cases


def synthetic_probability_controls(
    count: int = 100, seed: int = STABILIZATION_PROBABILITY_SEED
) -> list[dict]:
    """Deterministic probability-only control cases with all values in [0, 1]."""
    cases: list[dict] = []
    for index in range(count):
        case_seed = seed + index
        rng = random.Random(case_seed)
        n = rng.randint(8, 12)
        targets = [rng.randint(0, 1) for _ in range(n)]
        if sum(targets) == 0:
            targets[0] = 1
        if sum(targets) == n:
            targets[-1] = 0
        preds = [rng.uniform(0.02, 0.98) for _ in range(n)]
        cases.append(
            {
                "id": index,
                "seed": case_seed,
                "n": n,
                "targets": targets,
                "preds": preds,
            }
        )
    return cases
