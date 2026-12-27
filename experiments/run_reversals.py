#!/usr/bin/env python3
"""S4: paired model-selection reversal witnesses on shared batch schedules."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torchmetrics  # noqa: E402
from common import REPORTS, write_json  # noqa: E402

from batchverdict.reversals import run_reversal_suite  # noqa: E402


def main() -> int:
    report = run_reversal_suite(30)
    report["torchmetrics_version"] = torchmetrics.__version__
    report["metric"] = "BinaryAccuracy"
    write_json(REPORTS / "reversals.json", report)
    print(
        f"reversals: {report['reversal_cases']}/{report['n_fixtures']} fixtures reverse "
        f"under a shared legal schedule; replay successes={report['replay_success_cases']}; "
        f"unshared witnesses={report['unshared_schedule_witnesses']}"
    )
    return 0 if report["reversal_cases"] >= 20 and report["replay_success_cases"] == 30 else 1


if __name__ == "__main__":
    raise SystemExit(main())
