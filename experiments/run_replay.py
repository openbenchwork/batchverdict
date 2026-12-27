#!/usr/bin/env python3
"""S3: replay extremal accuracy schedules for 100 datasets through real TorchMetrics."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torchmetrics  # noqa: E402
from common import REPORTS, schedule_json, write_json  # noqa: E402

from batchverdict.core import exact_accuracy_bounds  # noqa: E402
from batchverdict.data import synthetic_replay_datasets  # noqa: E402
from batchverdict.metrics import replay_accuracy  # noqa: E402

TOLERANCE = 1e-6


def main() -> int:
    datasets = synthetic_replay_datasets(100)
    rows: list[dict] = []
    scores_checked = 0
    scores_matching = 0
    max_error = 0.0
    varying_datasets = 0
    for dataset in datasets:
        preds = dataset["preds"]
        targets = dataset["targets"]
        bounds = exact_accuracy_bounds(preds, targets)
        if bounds.accuracy_range > 0:
            varying_datasets += 1
        checks = []
        for extremum, schedule, predicted in (
            ("min", bounds.argmin_schedule, bounds.min_accuracy),
            ("max", bounds.argmax_schedule, bounds.max_accuracy),
        ):
            actual = replay_accuracy(preds, targets, schedule)
            error = abs(actual - predicted)
            scores_checked += 1
            matches = error <= TOLERANCE
            scores_matching += int(matches)
            max_error = max(max_error, error)
            checks.append(
                {
                    "extremum": extremum,
                    "schedule": schedule_json(schedule),
                    "predicted_accuracy": predicted,
                    "torchmetrics_accuracy": actual,
                    "abs_error": error,
                    "matches_within_tolerance": matches,
                }
            )
        rows.append(
            {
                "id": dataset["id"],
                "seed": dataset["seed"],
                "n": dataset["n"],
                "targets": targets,
                "preds": preds,
                "exact_bounds": {
                    "min_correct": bounds.min_correct,
                    "max_correct": bounds.max_correct,
                    "min_accuracy": bounds.min_accuracy,
                    "max_accuracy": bounds.max_accuracy,
                    "accuracy_range": bounds.accuracy_range,
                },
                "replays": checks,
            }
        )
    report = {
        "suite": "extremal_schedule_native_replay",
        "torchmetrics_version": torchmetrics.__version__,
        "metric": "BinaryAccuracy",
        "num_datasets": len(datasets),
        "scores_checked": scores_checked,
        "scores_matching_within_1e-6": scores_matching,
        "max_abs_error": max_error,
        "tolerance": TOLERANCE,
        "datasets_with_positive_exact_range": varying_datasets,
        "all_200_scores_match": scores_checked == 200
        and scores_matching == 200
        and max_error <= TOLERANCE,
        "datasets": rows,
    }
    write_json(REPORTS / "replay.json", report)
    print(
        f"replay: {scores_matching}/{scores_checked} scores match within {TOLERANCE}, "
        f"max error={max_error:.3e}, varying datasets={varying_datasets}"
    )
    return 0 if report["all_200_scores_match"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
