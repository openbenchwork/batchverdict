#!/usr/bin/env python3
"""Automated pre-registered gate check for batchverdict.

Runs the real S1-S5 experiment commands, reads the freshly generated artifacts
and ``reports/prior_art.json``, and writes ``reports/gate.json``. No observed
outcome is hardcoded.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torchmetrics  # noqa: E402
from common import REPORTS, read_json, write_json  # noqa: E402


def _run(command: list[str], *, timeout: int = 600) -> dict:
    env = dict(os.environ)
    env.setdefault("PYTHONHASHSEED", "0")
    proc = subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )
    display = [
        "python" if part == sys.executable else part.replace(f"{ROOT}/", "")
        for part in command
    ]
    timing = re.compile(r" in [0-9.]+s")
    return {
        "command": " ".join(display),
        "returncode": proc.returncode,
        "stdout_tail": [timing.sub(" in <time>s", line) for line in proc.stdout.strip().splitlines()[-5:]],
        "stderr_tail": [timing.sub(" in <time>s", line) for line in proc.stderr.strip().splitlines()[-5:]],
    }


def main() -> int:
    REPORTS.mkdir(parents=True, exist_ok=True)
    run_log: dict[str, dict] = {}

    run_log["s1_issue_2195"] = _run(
        [sys.executable, str(ROOT / "experiments" / "run_issue_2195.py")]
    )
    run_log["s1_pytest"] = _run(
        [sys.executable, "-m", "pytest", "-q", "tests/issue_2195"]
    )
    run_log["s2_bounds"] = _run(
        [sys.executable, str(ROOT / "experiments" / "run_bounds.py")]
    )
    run_log["s3_replay"] = _run(
        [sys.executable, str(ROOT / "experiments" / "run_replay.py")]
    )
    run_log["s4_reversals"] = _run(
        [sys.executable, str(ROOT / "experiments" / "run_reversals.py")]
    )
    run_log["s5_stabilization"] = _run(
        [sys.executable, str(ROOT / "experiments" / "run_stabilization.py")]
    )

    s1 = read_json(REPORTS / "s1_issue_2195.json")
    bounds = read_json(REPORTS / "bounds.json")
    replay = read_json(REPORTS / "replay.json")
    reversals = read_json(REPORTS / "reversals.json")
    stabilization = read_json(REPORTS / "stabilization.json")
    prior_art = read_json(REPORTS / "prior_art.json")

    # --- Success criteria (copy of GATE.md wording, no threshold weakened) ---
    s1_pytest_rc = run_log["s1_pytest"]["returncode"]
    s1_diff = float(s1["auroc"]["absolute_difference"])
    s1_passed = bool(
        s1_pytest_rc == 0
        and s1["torchmetrics_version"] == "1.8.2"
        and s1["identical_ordered_predictions"]
        and s1_diff >= 0.25
    )
    criteria = [
        {
            "id": "S1",
            "description": (
                "pytest tests/issue_2195 produces BinaryAUROC difference >=0.25 between two "
                "batch schedules using identical ordered predictions on pinned affected "
                "TorchMetrics release."
            ),
            "threshold": (
                "pytest -q tests/issue_2195 exit 0; BinaryAUROC difference >= 0.25; "
                "torchmetrics==1.8.2"
            ),
            "observed": {
                "auroc_difference": s1_diff,
                "single_batch_auroc": s1["auroc"]["single_batch_auroc"],
                "split_batch_auroc": s1["auroc"]["split_batch_auroc"],
                "identical_ordered_predictions": s1["identical_ordered_predictions"],
                "torchmetrics_version": s1["torchmetrics_version"],
                "pytest_returncode": s1_pytest_rc,
                "pytest_stdout_tail": run_log["s1_pytest"]["stdout_tail"],
                "experiment_returncode": run_log["s1_issue_2195"]["returncode"],
            },
            "passed": s1_passed,
        },
        {
            "id": "S2",
            "description": (
                "bounds.json exact agreement between dynamic programming and exhaustive "
                "enumeration of all permitted contiguous partitions for accuracy and paired "
                "accuracy differences across 100 deterministic datasets of 6–12 samples."
            ),
            "threshold": (
                "100 datasets with n in 6..12; 0 mismatches for accuracy and paired difference; "
                "0 analytic-vs-TorchMetrics interval mismatches; exact equality"
            ),
            "observed": {
                "num_datasets": bounds["num_datasets"],
                "n_values": bounds["n_values"],
                "partitions_enumerated_total": bounds["partitions_enumerated_total"],
                "accuracy_mismatches": bounds["dp_vs_exhaustive_accuracy_mismatches"],
                "paired_difference_mismatches": bounds["dp_vs_exhaustive_paired_difference_mismatches"],
                "float_exact_value_mismatches": bounds["float_exact_value_mismatches"],
                "max_abs_accuracy_difference": bounds["max_abs_accuracy_difference"],
                "max_abs_paired_difference": bounds["max_abs_paired_difference"],
                "analytic_vs_torchmetrics_interval_mismatches": bounds[
                    "analytic_vs_torchmetrics_interval_mismatches"
                ],
                "all_exact_match": bounds["all_exact_match"],
                "torchmetrics_version": bounds["torchmetrics_version"],
                "experiment_returncode": run_log["s2_bounds"]["returncode"],
            },
            "passed": bool(
                bounds["num_datasets"] == 100
                and bounds["n_values"] == [6, 7, 8, 9, 10, 11, 12]
                and bounds["dp_vs_exhaustive_accuracy_mismatches"] == 0
                and bounds["dp_vs_exhaustive_paired_difference_mismatches"] == 0
                and bounds["float_exact_value_mismatches"] == 0
                and bounds["analytic_vs_torchmetrics_interval_mismatches"] == 0
                and bounds["max_abs_accuracy_difference"] == 0.0
                and bounds["max_abs_paired_difference"] == 0.0
                and bounds["all_exact_match"]
            ),
        },
        {
            "id": "S3",
            "description": (
                "replay extremal schedules from 100 additional datasets through actual "
                "TorchMetrics; all 200 scores match predicted within 1e-6."
            ),
            "threshold": "100 datasets; 200/200 scores with abs error <= 1e-6",
            "observed": {
                "num_datasets": replay["num_datasets"],
                "scores_checked": replay["scores_checked"],
                "scores_matching_within_1e-6": replay["scores_matching_within_1e-6"],
                "max_abs_error": replay["max_abs_error"],
                "tolerance": replay["tolerance"],
                "datasets_with_positive_exact_range": replay["datasets_with_positive_exact_range"],
                "torchmetrics_version": replay["torchmetrics_version"],
                "experiment_returncode": run_log["s3_replay"]["returncode"],
            },
            "passed": bool(
                replay["num_datasets"] == 100
                and replay["scores_checked"] == 200
                and replay["scores_matching_within_1e-6"] == 200
                and replay["max_abs_error"] <= 1e-6
                and replay["all_200_scores_match"]
            ),
        },
        {
            "id": "S4",
            "description": (
                "on 30 independently seeded ambiguous paired fixtures, >=20 cases where "
                "winning model changes under a shared legal batch schedule; both schedules "
                "replay successfully in TorchMetrics."
            ),
            "threshold": (
                "30 fixtures; >=20 strict winner reversals; both schedules replay for both "
                "models within 1e-6; all reversal witnesses share one schedule across models"
            ),
            "observed": {
                "n_fixtures": reversals["n_fixtures"],
                "reversal_cases": reversals["reversal_cases"],
                "replay_success_cases": reversals["replay_success_cases"],
                "shared_schedule_cases": reversals["shared_schedule_cases"],
                "unshared_schedule_witnesses": reversals["unshared_schedule_witnesses"],
                "max_abs_replay_error": reversals["max_abs_replay_error"],
                "tolerance": reversals["tolerance"],
                "fixture_seeds": reversals["fixture_seeds"],
                "torchmetrics_version": reversals["torchmetrics_version"],
                "experiment_returncode": run_log["s4_reversals"]["returncode"],
            },
            "passed": bool(
                reversals["n_fixtures"] == 30
                and reversals["reversal_cases"] >= 20
                and reversals["replay_success_cases"] == 30
                and reversals["shared_schedule_cases"] == 30
                and reversals["unshared_schedule_witnesses"] == 0
                and reversals["max_abs_replay_error"] <= 1e-6
            ),
        },
        {
            "id": "S5",
            "description": (
                "across 100 declared-logit cases + 100 probability controls, explicit "
                "preprocessing leaves accuracy variation <=1e-6 across 20 schedules per case; "
                "zero false instability findings on probability controls."
            ),
            "threshold": (
                "100 logit cases + 100 controls; 20 schedules each; max variation <= 1e-6; "
                "0 false instability findings on probability controls"
            ),
            "observed": {
                "logit_cases": stabilization["logit_cases"],
                "probability_controls": stabilization["probability_controls"],
                "all_cases": stabilization["all_cases"],
                "min_schedules_tested_per_case": stabilization["min_schedules_tested_per_case"],
                "max_schedules_tested_per_case": stabilization["max_schedules_tested_per_case"],
                "max_variation_logit_cases": stabilization["max_variation_logit_cases"],
                "max_variation_probability_controls": stabilization[
                    "max_variation_probability_controls"
                ],
                "max_variation_all_cases": stabilization["max_variation_all_cases"],
                "false_instability_findings_on_probability_controls": stabilization[
                    "false_instability_findings_on_probability_controls"
                ],
                "pre_fix_unstable_logit_cases": stabilization["pre_fix_unstable_logit_cases"],
                "all_per_case_predictions_match": stabilization["all_per_case_predictions_match"],
                "torchmetrics_version": stabilization["torchmetrics_version"],
                "experiment_returncode": run_log["s5_stabilization"]["returncode"],
            },
            "passed": bool(
                stabilization["logit_cases"] == 100
                and stabilization["probability_controls"] == 100
                and stabilization["min_schedules_tested_per_case"] == 20
                and stabilization["max_schedules_tested_per_case"] == 20
                and stabilization["max_variation_logit_cases"] <= 1e-6
                and stabilization["max_variation_probability_controls"] <= 1e-6
                and stabilization["max_variation_all_cases"] <= 1e-6
                and stabilization["false_instability_findings_on_probability_controls"] == 0
                and stabilization["all_per_case_predictions_match"]
                and stabilization["passed"]
            ),
        },
    ]

    # --- Kill criteria ---
    exact_bounds_contradiction = bool(
        bounds["dp_vs_exhaustive_accuracy_mismatches"] > 0
        or bounds["dp_vs_exhaustive_paired_difference_mismatches"] > 0
        or bounds["float_exact_value_mismatches"] > 0
        or bounds["analytic_vs_torchmetrics_interval_mismatches"] > 0
        or bounds["max_abs_accuracy_difference"] != 0.0
        or bounds["max_abs_paired_difference"] != 0.0
    )
    kill_criteria = [
        {
            "id": "K1",
            "description": "exhaustive enumeration contradicts bounds",
            "observed": {
                "dp_vs_exhaustive_accuracy_mismatches": bounds["dp_vs_exhaustive_accuracy_mismatches"],
                "dp_vs_exhaustive_paired_difference_mismatches": bounds[
                    "dp_vs_exhaustive_paired_difference_mismatches"
                ],
                "float_exact_value_mismatches": bounds["float_exact_value_mismatches"],
                "analytic_vs_torchmetrics_interval_mismatches": bounds[
                    "analytic_vs_torchmetrics_interval_mismatches"
                ],
                "max_abs_accuracy_difference": bounds["max_abs_accuracy_difference"],
                "max_abs_paired_difference": bounds["max_abs_paired_difference"],
            },
            "triggered": exact_bounds_contradiction,
        },
        {
            "id": "K2",
            "description": "paired winner reversal requires different schedules for two models",
            "observed": {
                "reversal_cases": reversals["reversal_cases"],
                "shared_schedule_cases": reversals["shared_schedule_cases"],
                "unshared_schedule_witnesses": reversals["unshared_schedule_witnesses"],
                "requires_different_schedules": bool(
                    reversals["unshared_schedule_witnesses"] > 0
                    or (reversals["reversal_cases"] > 0 and reversals["shared_schedule_cases"] == 0)
                ),
            },
            "triggered": bool(
                reversals["unshared_schedule_witnesses"] > 0
                or (reversals["reversal_cases"] > 0 and reversals["shared_schedule_cases"] == 0)
            ),
        },
    ]

    probe = prior_art["equivalent_capability_probe"]
    metric_diff_equivalent = bool(
        probe["exact_contiguous_partition_bounds_api"]["present"]
        or probe["shared_schedule_paired_reversal_witness_api"]["present"]
        or probe["explicit_preprocessing_stabilization_api"]["present"]
    )
    unique_capabilities = {
        "exact_contiguous_partition_bounds": bool(
            bounds.get("num_datasets", 0) > 0 and bounds.get("all_exact_match", False)
        ),
        "shared_schedule_paired_reversal_witnesses": bool(
            reversals.get("n_fixtures", 0) > 0 and reversals.get("shared_schedule_cases", 0) > 0
        ),
        "explicit_preprocessing_stabilization": bool(stabilization.get("all_cases", 0) > 0),
    }
    duplicate_of_metric_diff = metric_diff_equivalent or not any(unique_capabilities.values())
    kill_criteria.append(
        {
            "id": "K3",
            "description": "project reduces to duplicate of metric-diff's diagnosis functionality",
            "observed": {
                "metric_diff_version_probed": prior_art["version"],
                "batchverdict_unique_capabilities_present": unique_capabilities,
                "metric_diff_equivalent_capability_present": {
                    "exact_contiguous_partition_bounds_api": probe[
                        "exact_contiguous_partition_bounds_api"
                    ]["present"],
                    "shared_schedule_paired_reversal_witness_api": probe[
                        "shared_schedule_paired_reversal_witness_api"
                    ]["present"],
                    "explicit_preprocessing_stabilization_api": probe[
                        "explicit_preprocessing_stabilization_api"
                    ]["present"],
                },
                "metric_diff_adjacent_batch_diagnostics_present": prior_art["adjacent_capabilities"][
                    "batch_consistency_diagnostics"
                ]["present"],
            },
            "triggered": bool(duplicate_of_metric_diff),
        }
    )

    all_success_passed = all(c["passed"] for c in criteria)
    kill_triggered = any(k["triggered"] for k in kill_criteria)
    gate_passed = bool(all_success_passed and not kill_triggered)
    gate = {
        "project": "batchverdict",
        "gate_preregistration": "GATE.md",
        "generated_by": "experiments/check_gate.py",
        "environment": {
            "python": f"{sys.version_info.major}.{sys.version_info.minor}",
            "torch": torch.__version__,
            "torchmetrics": torchmetrics.__version__,
            "numpy": np.__version__,
        },
        "criteria": criteria,
        "kill_criteria": kill_criteria,
        "all_success_passed": all_success_passed,
        "kill_triggered": kill_triggered,
        "gate_passed": gate_passed,
        "runs": run_log,
    }
    write_json(REPORTS / "gate.json", gate)
    print(
        f"gate_passed={gate_passed} all_success_passed={all_success_passed} "
        f"kill_triggered={kill_triggered}"
    )
    for criterion in criteria:
        print(f"  {criterion['id']}: passed={criterion['passed']}")
    for kill in kill_criteria:
        print(f"  {kill['id']}: triggered={kill['triggered']}")
    return 0 if gate_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
