#!/usr/bin/env python3
"""Replay-based sensitivity analysis for BinaryAUROC and BinaryF1Score."""

from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torchmetrics  # noqa: E402
from common import REPORTS, write_json  # noqa: E402

from batchverdict.data import _sample_prediction  # noqa: E402
from batchverdict.metrics import sensitivity_analysis  # noqa: E402

BASE_SEED = 424242
N_DATASETS = 20
N_SCHEDULES = 20


def _build_datasets(count: int) -> list[dict]:
    out: list[dict] = []
    index = 0
    while len(out) < count:
        seed = BASE_SEED + index
        rng = random.Random(seed)
        n = 8 + (index % 5)
        targets = [rng.randint(0, 1) for _ in range(n)]
        if sum(targets) == 0 or sum(targets) == n:
            index += 1
            continue
        preds = [_sample_prediction(rng, 0.30) for _ in range(n)]
        out.append(
            {
                "id": len(out),
                "seed": seed,
                "n": n,
                "targets": targets,
                "preds": preds,
            }
        )
        index += 1
    return out


def main() -> int:
    datasets = _build_datasets(N_DATASETS)
    rows: list[dict] = []
    for dataset in datasets:
        result = sensitivity_analysis(
            dataset["preds"],
            dataset["targets"],
            n_schedules=N_SCHEDULES,
            seed=dataset["seed"],
            metrics=("accuracy", "auroc", "f1"),
        )
        rows.append(
            {
                "id": dataset["id"],
                "seed": dataset["seed"],
                "n": dataset["n"],
                "targets": dataset["targets"],
                "preds": dataset["preds"],
                "summary": result["summary"],
                "n_schedules": result["n_schedules"],
            }
        )
    aggregate = {
        metric: {
            "max_observed_range": max(row["summary"][metric]["range"] for row in rows),
            "mean_observed_range": sum(row["summary"][metric]["range"] for row in rows) / len(rows),
            "datasets_with_positive_range": sum(
                int(row["summary"][metric]["range"] > 0) for row in rows
            ),
        }
        for metric in ("accuracy", "auroc", "f1")
    }
    report = {
        "suite": "replay_sampled_sensitivity",
        "torchmetrics_version": torchmetrics.__version__,
        "method": "20 deterministic legal schedules per dataset replayed through real TorchMetrics",
        "exact_bounds_claimed": {"accuracy": True, "auroc": False, "f1": False},
        "num_datasets": len(rows),
        "n_schedules_per_dataset": N_SCHEDULES,
        "aggregate": aggregate,
        "datasets": rows,
    }
    write_json(REPORTS / "sensitivity.json", report)
    print(
        "sensitivity: "
        + ", ".join(
            f"{metric} max range={aggregate[metric]['max_observed_range']:.4f} "
            f"({aggregate[metric]['datasets_with_positive_range']}/{len(rows)} datasets varying)"
            for metric in ("accuracy", "auroc", "f1")
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
