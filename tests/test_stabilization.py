import math
import random

import numpy as np
import pytest

from batchverdict.core import deterministic_schedules, validate_schedule
from batchverdict.stabilization import (
    detect_accuracy_instability,
    preprocess_predictions,
)


def test_preprocess_logits_converts_all_values_to_probabilities():
    values = [0.2, 0.2, -1.0]
    fixed = preprocess_predictions(values, "logits")
    assert fixed.dtype == np.float32
    assert np.all((fixed >= 0.0) & (fixed <= 1.0))
    assert fixed[0] == pytest.approx(1 / (1 + math.exp(-0.2)), abs=1e-6)
    # Explicit declared-logit processing sigmoids values even though 0.2 is in [0, 1].
    assert fixed[0] > 0.5


def test_preprocess_probabilities_is_identity_and_validates_range():
    values = [0.1, 0.5, 0.9]
    fixed = preprocess_predictions(values, "probabilities")
    assert np.allclose(fixed, values, atol=1e-7)
    with pytest.raises(ValueError):
        preprocess_predictions([-0.1, 0.5], "probabilities")
    with pytest.raises(ValueError):
        preprocess_predictions([0.5, 1.1], "probabilities")
    with pytest.raises(ValueError):
        preprocess_predictions([float("nan"), 0.5], "logits")
    with pytest.raises(ValueError):
        preprocess_predictions([0.2], "unknown")  # type: ignore[arg-type]


def test_detector_flags_logits_and_not_probability_controls():
    unstable = detect_accuracy_instability([0.2, 0.2, 0.2, -1.0], [1, 1, 1, 0])
    assert unstable["unstable"] is True
    assert unstable["accuracy_variation"] == pytest.approx(0.75)
    assert validate_schedule([tuple(b) for b in unstable["argmin_schedule"]], 4)
    assert validate_schedule([tuple(b) for b in unstable["argmax_schedule"]], 4)
    assert unstable["max_accuracy"] == pytest.approx(1.0)
    assert unstable["min_accuracy"] == pytest.approx(0.25)

    rng = random.Random(11)
    for _ in range(10):
        preds = [rng.uniform(0.01, 0.99) for _ in range(9)]
        targets = [rng.randint(0, 1) for _ in range(9)]
        finding = detect_accuracy_instability(preds, targets)
        assert finding["unstable"] is False
        assert finding["accuracy_variation"] == 0.0


def test_preprocessed_logits_are_stable_under_exact_bounds():
    preds = [0.2, 0.2, 0.2, -2.0, 1.5, 0.35]
    targets = [1, 1, 1, 0, 1, 0]
    fixed = preprocess_predictions(preds, "logits")
    finding = detect_accuracy_instability(fixed, targets, tolerance=1e-6)
    assert finding["unstable"] is False
    assert finding["accuracy_variation"] <= 1e-6
    for schedule in deterministic_schedules(len(preds), 20, seed=3):
        validate_schedule(schedule, len(preds))
