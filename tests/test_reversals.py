import pytest

from batchverdict.core import (
    accuracy_for_schedule,
    exact_paired_difference_bounds,
    validate_schedule,
)
from batchverdict.reversals import (
    build_ambiguous_fixture,
    replay_shared_schedule_fixture,
    run_reversal_suite,
)


def test_ambiguous_fixture_is_deterministic_and_shared():
    seed = 20261227
    fixture = build_ambiguous_fixture(0, seed)
    again = build_ambiguous_fixture(0, seed)
    assert fixture == again
    assert fixture["n"] in range(8, 13)
    assert len(fixture["targets"]) == fixture["n"]
    assert len(fixture["preds_a"]) == fixture["n"] == len(fixture["preds_b"])
    validate_schedule(fixture["baseline_schedule"], fixture["n"])
    validate_schedule(fixture["reversal_schedule"], fixture["n"])
    assert fixture["baseline_schedule"] != fixture["reversal_schedule"]
    bounds = exact_paired_difference_bounds(
        fixture["preds_a"], fixture["preds_b"], fixture["targets"]
    )
    assert bounds.min_diff_correct < 0 < bounds.max_diff_correct
    assert fixture["baseline_winner"] != fixture["reversal_winner"]


@pytest.mark.live
def test_reversal_replay_uses_shared_schedule_and_matches_torchmetrics():
    fixture = build_ambiguous_fixture(0, 20261227)
    replay = replay_shared_schedule_fixture(fixture)
    assert replay["replay_matches_prediction"] is True
    assert replay["winner_changed"] is True
    assert replay["max_abs_prediction_error"] <= 1e-6
    usage = replay["schedules_used"]
    assert usage["baseline"]["model_a"] == usage["baseline"]["model_b"]
    assert usage["reversal"]["model_a"] == usage["reversal"]["model_b"]


@pytest.mark.live
def test_reversal_suite_has_at_least_twenty_shared_reversals():
    suite = run_reversal_suite(30)
    assert suite["n_fixtures"] == 30
    assert suite["reversal_cases"] >= 20
    assert suite["shared_schedule_cases"] == 30
    assert suite["unshared_schedule_witnesses"] == 0
    assert suite["replay_success_cases"] == 30
    # Every fixture's reversal must be attainable on a schedule that both models share.
    for fixture in suite["fixtures"]:
        used = fixture["replay"]["schedules_used"]
        assert used["baseline"]["model_a"] == used["baseline"]["model_b"]
        assert used["reversal"]["model_a"] == used["reversal"]["model_b"]
        assert fixture["baseline_scores"]["model_a"] == pytest.approx(
            accuracy_for_schedule(
                fixture["preds_a"], fixture["targets"], fixture["baseline_schedule"]
            )
        )
