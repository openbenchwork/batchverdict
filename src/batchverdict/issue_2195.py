"""Reproducer for TorchMetrics issue #2195 (per-batch logit auto-detection)."""

from __future__ import annotations

import torchmetrics

from .core import validate_schedule
from .metrics import replay_accuracy, replay_auroc

ISSUE_PREDS = (-2.0, -2.0, -2.0, 0.1)
ISSUE_TARGETS = (0, 0, 0, 1)
SINGLE_BATCH = ((0, 4),)
SPLIT_BATCH = ((0, 3), (3, 4))

# The small constructive accuracy example quoted in the proposal.
ACCURACY_PREDS = (0.2, 0.2, -1.0)
ACCURACY_TARGETS = (1, 1, 0)
ACCURACY_SINGLE_BATCH = ((0, 3),)
ACCURACY_SPLIT_BATCH = ((0, 1), (1, 2), (2, 3))


def reproduce_issue_2195() -> dict:
    """Replay both batch schedules through real TorchMetrics CPU metrics."""
    version = torchmetrics.__version__
    validate_schedule(SINGLE_BATCH, len(ISSUE_TARGETS))
    validate_schedule(SPLIT_BATCH, len(ISSUE_TARGETS))
    auroc_single = replay_auroc(ISSUE_PREDS, ISSUE_TARGETS, SINGLE_BATCH)
    auroc_split = replay_auroc(ISSUE_PREDS, ISSUE_TARGETS, SPLIT_BATCH)
    auroc_difference = abs(auroc_single - auroc_split)

    validate_schedule(ACCURACY_SINGLE_BATCH, len(ACCURACY_TARGETS))
    validate_schedule(ACCURACY_SPLIT_BATCH, len(ACCURACY_TARGETS))
    acc_single = replay_accuracy(ACCURACY_PREDS, ACCURACY_TARGETS, ACCURACY_SINGLE_BATCH)
    acc_split = replay_accuracy(ACCURACY_PREDS, ACCURACY_TARGETS, ACCURACY_SPLIT_BATCH)

    return {
        "issue": "Lightning-AI/torchmetrics#2195",
        "torchmetrics_version": version,
        "predictions": list(ISSUE_PREDS),
        "targets": list(ISSUE_TARGETS),
        "identical_ordered_predictions": True,
        "auroc": {
            "single_batch_schedule": [list(b) for b in SINGLE_BATCH],
            "split_batch_schedule": [list(b) for b in SPLIT_BATCH],
            "single_batch_auroc": auroc_single,
            "split_batch_auroc": auroc_split,
            "absolute_difference": auroc_difference,
            "threshold": 0.25,
            "passed": auroc_difference >= 0.25,
        },
        "accuracy_example": {
            "predictions": list(ACCURACY_PREDS),
            "targets": list(ACCURACY_TARGETS),
            "single_batch_schedule": [list(b) for b in ACCURACY_SINGLE_BATCH],
            "split_batch_schedule": [list(b) for b in ACCURACY_SPLIT_BATCH],
            "single_batch_accuracy": acc_single,
            "split_batch_accuracy": acc_split,
            "absolute_difference": abs(acc_single - acc_split),
        },
    }
