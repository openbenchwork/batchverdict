import pytest
import torchmetrics

from batchverdict.core import validate_schedule
from batchverdict.issue_2195 import (
    ACCURACY_PREDS,
    ACCURACY_SINGLE_BATCH,
    ACCURACY_SPLIT_BATCH,
    ACCURACY_TARGETS,
    ISSUE_PREDS,
    ISSUE_TARGETS,
    SINGLE_BATCH,
    SPLIT_BATCH,
    reproduce_issue_2195,
)

pytestmark = pytest.mark.live


def test_pinned_affected_torchmetrics_release():
    assert torchmetrics.__version__ == "1.8.2"


def test_issue_2195_binary_auroc_difference_at_least_0_25():
    validate_schedule(SINGLE_BATCH, len(ISSUE_TARGETS))
    validate_schedule(SPLIT_BATCH, len(ISSUE_TARGETS))
    report = reproduce_issue_2195()
    assert report["issue"] == "Lightning-AI/torchmetrics#2195"
    assert report["identical_ordered_predictions"] is True
    assert report["predictions"] == list(ISSUE_PREDS)
    assert report["targets"] == list(ISSUE_TARGETS)
    assert report["auroc"]["single_batch_auroc"] == pytest.approx(1.0)
    assert report["auroc"]["split_batch_auroc"] == pytest.approx(0.0)
    assert report["auroc"]["absolute_difference"] >= 0.25
    assert report["auroc"]["passed"] is True


def test_proposal_tiny_accuracy_example_changes_with_batching():
    validate_schedule(ACCURACY_SINGLE_BATCH, len(ACCURACY_TARGETS))
    validate_schedule(ACCURACY_SPLIT_BATCH, len(ACCURACY_TARGETS))
    report = reproduce_issue_2195()
    example = report["accuracy_example"]
    assert example["predictions"] == list(ACCURACY_PREDS)
    assert example["single_batch_accuracy"] == pytest.approx(1.0)
    assert example["split_batch_accuracy"] == pytest.approx(1 / 3, abs=1e-6)
