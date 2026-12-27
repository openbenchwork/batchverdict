#!/usr/bin/env python3
"""S5: explicit preprocessing stabilization and probability-control false-alarm check."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torchmetrics  # noqa: E402
from common import REPORTS, write_json  # noqa: E402

from batchverdict.data import (  # noqa: E402
    synthetic_declared_logit_cases,
    synthetic_probability_controls,
)
from batchverdict.stabilization import (  # noqa: E402
    detect_accuracy_instability,
    preprocess_predictions,
    score_variation_across_schedules,
)

TOLERANCE = 1e-6
N_SCHEDULES = 20


def _run_case(case: dict, declared: str) -> tuple[dict, dict]:
    preprocessed = preprocess_predictions(case["preds"], declared)  # type: ignore[arg-type]
    variation = score_variation_across_schedules(
        preprocessed,
        case["targets"],
        n_schedules=N_SCHEDULES,
        seed=case["seed"],
    )
    raw_finding = detect_accuracy_instability(case["preds"], case["targets"], tolerance=TOLERANCE)
    row = {
        "id": case["id"],
        "seed": case["seed"],
        "n": case["n"],
        "declared": declared,
        "schedules_tested": variation["n_schedules"],
        "accuracy_variation": variation["accuracy_variation"],
        "min_accuracy": variation["min_score"],
        "max_accuracy": variation["max_score"],
        "max_prediction_error": variation["max_prediction_error"],
        "max_abs_prediction_error_within_tolerance": variation["max_prediction_error"] <= TOLERANCE,
        "pre_fix_exact_accuracy_variation": raw_finding["accuracy_variation"],
        "pre_fix_unstable": raw_finding["unstable"],
    }
    return row, raw_finding


def main() -> int:
    logit_cases = synthetic_declared_logit_cases(100)
    controls = synthetic_probability_controls(100)

    logit_rows: list[dict] = []
    for case in logit_cases:
        row, _ = _run_case(case, "logits")
        logit_rows.append(row)

    control_rows: list[dict] = []
    false_instability_findings = 0
    for case in controls:
        row, raw_finding = _run_case(case, "probabilities")
        if raw_finding["unstable"]:
            false_instability_findings += 1
        control_rows.append(row)

    all_rows = logit_rows + control_rows
    max_logit_variation = max((row["accuracy_variation"] for row in logit_rows), default=float("nan"))
    max_control_variation = max(
        (row["accuracy_variation"] for row in control_rows), default=float("nan")
    )
    max_all_variation = max((row["accuracy_variation"] for row in all_rows), default=float("nan"))
    min_schedules = min((row["schedules_tested"] for row in all_rows), default=0)
    max_schedules = max((row["schedules_tested"] for row in all_rows), default=0)
    pre_fix_unstable_logit_cases = sum(int(row["pre_fix_unstable"]) for row in logit_rows)
    concatenated_detection = detect_accuracy_instability(
        preprocess_predictions(logit_cases[0]["preds"], "logits"),
        logit_cases[0]["targets"],
        tolerance=TOLERANCE,
    )

    report = {
        "suite": "explicit_preprocessing_stabilization",
        "torchmetrics_version": torchmetrics.__version__,
        "metric": "BinaryAccuracy",
        "tolerance": TOLERANCE,
        "schedules_per_case_target": N_SCHEDULES,
        "logit_cases": len(logit_rows),
        "probability_controls": len(control_rows),
        "all_cases": len(all_rows),
        "min_schedules_tested_per_case": min_schedules,
        "max_schedules_tested_per_case": max_schedules,
        "max_variation_logit_cases": max_logit_variation,
        "max_variation_probability_controls": max_control_variation,
        "max_variation_all_cases": max_all_variation,
        "pre_fix_unstable_logit_cases": pre_fix_unstable_logit_cases,
        "false_instability_findings_on_probability_controls": false_instability_findings,
        "all_cases_have_20_schedules": min_schedules == N_SCHEDULES and max_schedules == N_SCHEDULES,
        "logit_case_0_post_fix_detector_unstable": concatenated_detection["unstable"],
        "passed": bool(
            len(logit_rows) == 100
            and len(control_rows) == 100
            and min_schedules == N_SCHEDULES
            and max_schedules == N_SCHEDULES
            and max_logit_variation <= TOLERANCE
            and max_control_variation <= TOLERANCE
            and false_instability_findings == 0
        ),
        "logit_case_results": logit_rows,
        "probability_control_results": control_rows,
    }
    # Ensure per-case replay predictions also matched TorchMetrics within tolerance.
    report["all_per_case_predictions_match"] = all(
        row["max_abs_prediction_error_within_tolerance"] for row in all_rows
    )
    write_json(REPORTS / "stabilization.json", report)
    print(
        f"stabilization: {len(logit_rows)} logit cases + {len(control_rows)} controls; "
        f"max variation logits={max_logit_variation:.3e}, controls={max_control_variation:.3e}; "
        f"false instability findings={false_instability_findings}; "
        f"pre-fix unstable logit cases={pre_fix_unstable_logit_cases}"
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
