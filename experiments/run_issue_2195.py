#!/usr/bin/env python3
"""Generate reports/s1_issue_2195.json from real TorchMetrics execution."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from common import REPORTS, write_json  # noqa: E402

from batchverdict.issue_2195 import reproduce_issue_2195  # noqa: E402


def main() -> int:
    report = reproduce_issue_2195()
    write_json(REPORTS / "s1_issue_2195.json", report)
    print(f"issue #2195: AUROC difference = {report['auroc']['absolute_difference']:.6f}")
    return 0 if report["auroc"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
