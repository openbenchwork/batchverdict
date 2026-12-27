#!/usr/bin/env python3
"""S2: compare exact DP bounds with exhaustive contiguous-partition enumeration."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torchmetrics  # noqa: E402
from common import REPORTS, schedule_json, write_json  # noqa: E402

from batchverdict.core import (  # noqa: E402
    exact_accuracy_bounds,
    exact_paired_difference_bounds,
    exhaustive_accuracy_bounds,
    interval_correct_table,
)
from batchverdict.data import synthetic_bounds_datasets  # noqa: E402
from batchverdict.metrics import torchmetrics_interval_correct_table  # noqa: E402


def main() -> int:
    datasets = synthetic_bounds_datasets(100)
    rows: list[dict] = []
    accuracy_mismatches = 0
    paired_mismatches = 0
    float_mismatches = 0
    interval_parity_mismatches = 0
    max_interval_rounding_error = 0.0
    max_accuracy_abs_difference = 0.0
    max_paired_abs_difference = 0.0
    total_partitions = 0
    for dataset in datasets:
        n = dataset["n"]
        targets = dataset["targets"]
        preds_a = dataset["preds_a"]
        preds_b = dataset["preds_b"]

        dp_a = exact_accuracy_bounds(preds_a, targets)
        dp_paired = exact_paired_difference_bounds(preds_a, preds_b, targets)

        table_a_tm, err_a = torchmetrics_interval_correct_table(preds_a, targets)
        table_b_tm, err_b = torchmetrics_interval_correct_table(preds_b, targets)
        table_a_analytic = interval_correct_table(preds_a, targets)
        table_b_analytic = interval_correct_table(preds_b, targets)
        parity_mismatch = int(
            (table_a_tm != table_a_analytic).sum() + (table_b_tm != table_b_analytic).sum()
        )
        interval_parity_mismatches += parity_mismatch
        max_interval_rounding_error = max(
            max_interval_rounding_error, float(err_a), float(err_b)
        )

        exhaustive = exhaustive_accuracy_bounds(
            preds_a,
            targets,
            preds_b=preds_b,
            interval_table_a=table_a_tm,
            interval_table_b=table_b_tm,
        )
        total_partitions += exhaustive.partitions_checked

        accuracy_exact = (
            dp_a.min_correct == exhaustive.min_correct
            and dp_a.max_correct == exhaustive.max_correct
        )
        paired_exact = (
            dp_paired.min_diff_correct == exhaustive.min_diff_correct
            and dp_paired.max_diff_correct == exhaustive.max_diff_correct
        )
        accuracy_float_exact = (
            dp_a.min_accuracy == exhaustive.min_accuracy
            and dp_a.max_accuracy == exhaustive.max_accuracy
        )
        paired_float_exact = (
            dp_paired.min_difference == exhaustive.min_difference
            and dp_paired.max_difference == exhaustive.max_difference
        )
        accuracy_mismatches += int(not accuracy_exact)
        paired_mismatches += int(not paired_exact)
        float_mismatches += int(not accuracy_float_exact) + int(not paired_float_exact)
        max_accuracy_abs_difference = max(
            max_accuracy_abs_difference,
            abs(dp_a.min_accuracy - exhaustive.min_accuracy),
            abs(dp_a.max_accuracy - exhaustive.max_accuracy),
        )
        max_paired_abs_difference = max(
            max_paired_abs_difference,
            abs(dp_paired.min_difference - float(exhaustive.min_difference)),
            abs(dp_paired.max_difference - float(exhaustive.max_difference)),
        )

        # Check that DP's reconstructed extremal schedules actually achieve the
        # claimed counts under the TorchMetrics-derived interval table.
        dp_schedule_agreement = True
        for sched, expected in (
            (dp_a.argmin_schedule, dp_a.min_correct),
            (dp_a.argmax_schedule, dp_a.max_correct),
        ):
            observed = sum(int(table_a_tm[i, j]) for i, j in sched)
            dp_schedule_agreement = dp_schedule_agreement and observed == expected
        for sched, expected in (
            (dp_paired.argmin_schedule, dp_paired.min_diff_correct),
            (dp_paired.argmax_schedule, dp_paired.max_diff_correct),
        ):
            observed = sum(
                int(table_a_tm[i, j]) - int(table_b_tm[i, j]) for i, j in sched
            )
            dp_schedule_agreement = dp_schedule_agreement and observed == expected

        rows.append(
            {
                "id": dataset["id"],
                "seed": dataset["seed"],
                "n": n,
                "targets": targets,
                "preds_a": preds_a,
                "preds_b": preds_b,
                "partitions_enumerated": exhaustive.partitions_checked,
                "dp": {
                    "accuracy": {
                        "min_correct": dp_a.min_correct,
                        "max_correct": dp_a.max_correct,
                        "min_accuracy": dp_a.min_accuracy,
                        "max_accuracy": dp_a.max_accuracy,
                        "argmin_schedule": schedule_json(dp_a.argmin_schedule),
                        "argmax_schedule": schedule_json(dp_a.argmax_schedule),
                    },
                    "paired_difference": {
                        "min_diff_correct": dp_paired.min_diff_correct,
                        "max_diff_correct": dp_paired.max_diff_correct,
                        "min_difference": dp_paired.min_difference,
                        "max_difference": dp_paired.max_difference,
                        "argmin_schedule": schedule_json(dp_paired.argmin_schedule),
                        "argmax_schedule": schedule_json(dp_paired.argmax_schedule),
                    },
                },
                "exhaustive_torchmetrics_intervals": {
                    "accuracy": {
                        "min_correct": exhaustive.min_correct,
                        "max_correct": exhaustive.max_correct,
                        "min_accuracy": exhaustive.min_accuracy,
                        "max_accuracy": exhaustive.max_accuracy,
                        "argmin_schedule": schedule_json(exhaustive.argmin_schedule),
                        "argmax_schedule": schedule_json(exhaustive.argmax_schedule),
                    },
                    "paired_difference": {
                        "min_diff_correct": exhaustive.min_diff_correct,
                        "max_diff_correct": exhaustive.max_diff_correct,
                        "min_difference": exhaustive.min_difference,
                        "max_difference": exhaustive.max_difference,
                        "argmin_schedule": schedule_json(exhaustive.argmin_diff_schedule),
                        "argmax_schedule": schedule_json(exhaustive.argmax_diff_schedule),
                    },
                },
                "accuracy_exact_match": accuracy_exact,
                "paired_difference_exact_match": paired_exact,
                "accuracy_float_exact_equal": accuracy_float_exact,
                "paired_difference_float_exact_equal": paired_float_exact,
                "dp_schedules_achieve_bounds_on_torchmetrics_intervals": dp_schedule_agreement,
                "analytic_vs_torchmetrics_interval_mismatches": parity_mismatch,
                "max_interval_rounding_error": max(float(err_a), float(err_b)),
            }
        )

    report = {
        "suite": "bounds_dp_vs_exhaustive_contiguous_partitions",
        "torchmetrics_version": torchmetrics.__version__,
        "partition_space": (
            "all contiguous partitions of the ordered samples (2**(n-1) schedules per dataset)"
        ),
        "num_datasets": len(datasets),
        "n_values": sorted({d["n"] for d in datasets}),
        "partitions_enumerated_total": total_partitions,
        "dp_vs_exhaustive_accuracy_mismatches": accuracy_mismatches,
        "dp_vs_exhaustive_paired_difference_mismatches": paired_mismatches,
        "float_exact_value_mismatches": float_mismatches,
        "max_abs_accuracy_difference": max_accuracy_abs_difference,
        "max_abs_paired_difference": max_paired_abs_difference,
        "analytic_vs_torchmetrics_interval_mismatches": interval_parity_mismatches,
        "max_interval_rounding_error": max_interval_rounding_error,
        "all_accuracy_schedules_agree": all(
            row["dp_schedules_achieve_bounds_on_torchmetrics_intervals"] for row in rows
        ),
        "all_exact_match": accuracy_mismatches == 0
        and paired_mismatches == 0
        and float_mismatches == 0,
        "datasets": rows,
    }
    write_json(REPORTS / "bounds.json", report)
    print(
        f"bounds: {len(datasets)} datasets, {total_partitions} partitions enumerated, "
        f"accuracy mismatches={accuracy_mismatches}, paired mismatches={paired_mismatches}, "
        f"interval parity mismatches={interval_parity_mismatches}"
    )
    return 0 if report["all_exact_match"] and interval_parity_mismatches == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
