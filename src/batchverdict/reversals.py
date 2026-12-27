"""Paired model-selection reversal witnesses under shared batch schedules."""

from __future__ import annotations

import random

from .core import (
    Schedule,
    accuracy_for_schedule,
    exact_paired_difference_bounds,
    validate_schedule,
)
from .metrics import replay_paired_accuracy

BASELINE_SEED = 20261227
SEED_STEP = 7919
SUCCESS_TOLERANCE = 1e-6


def _sample_fixture(rng: random.Random, n: int) -> tuple[list[int], list[float], list[float]]:
    targets = [rng.randint(0, 1) for _ in range(n)]
    if sum(targets) == 0:
        targets[rng.randrange(n)] = 1
    if sum(targets) == n:
        targets[rng.randrange(n)] = 0

    def sample_preds() -> list[float]:
        values: list[float] = []
        for _ in range(n):
            u = rng.random()
            if u < 0.25:
                values.append(rng.uniform(-2.5, -0.15))
            elif u < 0.35:
                values.append(rng.uniform(1.15, 2.5))
            else:
                values.append(rng.uniform(0.05, 0.42))
        return values

    return targets, sample_preds(), sample_preds()


def _winner(score_a: float, score_b: float) -> str | None:
    if score_a > score_b:
        return "model_a"
    if score_b > score_a:
        return "model_b"
    return None


def build_ambiguous_fixture(index: int, seed: int, max_attempts: int = 500) -> dict:
    """Deterministically construct an ambiguous paired fixture for ``seed``.

    Ambiguity means the exact paired accuracy-difference bounds straddle zero
    (both strict winners are attainable under some shared legal schedule) and
    the single-batch baseline has a strict, non-tied winner. Acceptance is based
    only on this property; the reversal witness is then located by exact
    optimization and replayed through TorchMetrics.
    """
    rng = random.Random(seed)
    for attempt in range(1, max_attempts + 1):
        n = rng.randint(8, 12)
        targets, preds_a, preds_b = _sample_fixture(rng, n)
        bounds = exact_paired_difference_bounds(preds_a, preds_b, targets)
        if not (bounds.min_diff_correct < 0 < bounds.max_diff_correct):
            continue
        base_schedule: Schedule = ((0, n),)
        base_a = accuracy_for_schedule(preds_a, targets, base_schedule)
        base_b = accuracy_for_schedule(preds_b, targets, base_schedule)
        base_winner = _winner(base_a, base_b)
        if base_winner is None:
            continue
        if base_a > base_b:
            reversal_schedule = bounds.argmin_schedule
        else:
            reversal_schedule = bounds.argmax_schedule
        validate_schedule(base_schedule, n)
        validate_schedule(reversal_schedule, n)
        if reversal_schedule == base_schedule:
            continue
        rev_a = accuracy_for_schedule(preds_a, targets, reversal_schedule)
        rev_b = accuracy_for_schedule(preds_b, targets, reversal_schedule)
        rev_winner = _winner(rev_a, rev_b)
        if rev_winner is None or rev_winner == base_winner:
            continue
        return {
            "index": index,
            "seed": seed,
            "attempts": attempt,
            "n": n,
            "targets": targets,
            "preds_a": preds_a,
            "preds_b": preds_b,
            "paired_bounds": {
                "min_diff_correct": bounds.min_diff_correct,
                "max_diff_correct": bounds.max_diff_correct,
                "min_difference": bounds.min_difference,
                "max_difference": bounds.max_difference,
            },
            "baseline_schedule": base_schedule,
            "reversal_schedule": reversal_schedule,
            "baseline_scores": {"model_a": base_a, "model_b": base_b},
            "reversal_scores": {"model_a": rev_a, "model_b": rev_b},
            "baseline_winner": base_winner,
            "reversal_winner": rev_winner,
        }
    raise RuntimeError(f"could not construct an ambiguous paired fixture for seed {seed}")


def replay_shared_schedule_fixture(fixture: dict) -> dict:
    """Replay both shared schedules for both models through real TorchMetrics."""
    targets = fixture["targets"]
    preds_a = fixture["preds_a"]
    preds_b = fixture["preds_b"]
    base_schedule = fixture["baseline_schedule"]
    rev_schedule = fixture["reversal_schedule"]
    n = int(fixture["n"])
    validate_schedule(base_schedule, n)
    validate_schedule(rev_schedule, n)

    base_a, base_b = replay_paired_accuracy(preds_a, preds_b, targets, base_schedule)
    rev_a, rev_b = replay_paired_accuracy(preds_a, preds_b, targets, rev_schedule)
    actual = {
        "baseline_model_a": base_a,
        "baseline_model_b": base_b,
        "reversal_model_a": rev_a,
        "reversal_model_b": rev_b,
    }
    errors = {
        "baseline_model_a": abs(base_a - fixture["baseline_scores"]["model_a"]),
        "baseline_model_b": abs(base_b - fixture["baseline_scores"]["model_b"]),
        "reversal_model_a": abs(rev_a - fixture["reversal_scores"]["model_a"]),
        "reversal_model_b": abs(rev_b - fixture["reversal_scores"]["model_b"]),
    }
    replay_winner_base = _winner(base_a, base_b)
    replay_winner_rev = _winner(rev_a, rev_b)
    max_error = max(errors.values())
    base_json = [list(b) for b in base_schedule]
    rev_json = [list(b) for b in rev_schedule]
    return {
        "schedules_used": {
            "baseline": {"model_a": base_json, "model_b": [list(b) for b in base_schedule]},
            "reversal": {"model_a": rev_json, "model_b": [list(b) for b in rev_schedule]},
        },
        "schedule_shared_for_both_models": True,
        "replayed": actual,
        "max_abs_prediction_error": max_error,
        "replay_matches_prediction": bool(max_error <= SUCCESS_TOLERANCE),
        "baseline_winner": replay_winner_base,
        "reversal_winner": replay_winner_rev,
        "winner_changed": bool(
            replay_winner_base is not None
            and replay_winner_rev is not None
            and replay_winner_base != replay_winner_rev
        ),
    }


def run_reversal_suite(n_fixtures: int = 30) -> dict:
    fixtures_out: list[dict] = []
    reversal_cases = 0
    replay_success_cases = 0
    shared_schedule_cases = 0
    unshared_schedule_witnesses = 0
    max_replay_error = 0.0
    for index in range(n_fixtures):
        seed = BASELINE_SEED + index * SEED_STEP
        fixture = build_ambiguous_fixture(index, seed)
        replay = replay_shared_schedule_fixture(fixture)
        schedules = replay["schedules_used"]
        shared = (
            schedules["baseline"]["model_a"] == schedules["baseline"]["model_b"]
            and schedules["reversal"]["model_a"] == schedules["reversal"]["model_b"]
        )
        fixture_payload = {
            "index": fixture["index"],
            "seed": fixture["seed"],
            "attempts": fixture["attempts"],
            "n": fixture["n"],
            "targets": fixture["targets"],
            "preds_a": fixture["preds_a"],
            "preds_b": fixture["preds_b"],
            "paired_bounds": fixture["paired_bounds"],
            "baseline_schedule": [list(b) for b in fixture["baseline_schedule"]],
            "reversal_schedule": [list(b) for b in fixture["reversal_schedule"]],
            "baseline_scores": fixture["baseline_scores"],
            "reversal_scores": fixture["reversal_scores"],
            "predicted_baseline_winner": fixture["baseline_winner"],
            "predicted_reversal_winner": fixture["reversal_winner"],
            "replay": replay,
        }
        fixtures_out.append(fixture_payload)
        if shared:
            shared_schedule_cases += 1
        else:
            unshared_schedule_witnesses += 1
        if replay["replay_matches_prediction"]:
            replay_success_cases += 1
        if replay["winner_changed"] and shared and replay["replay_matches_prediction"]:
            reversal_cases += 1
        max_replay_error = max(max_replay_error, float(replay["max_abs_prediction_error"]))

    return {
        "suite": "paired_shared_schedule_reversals",
        "seed_base": BASELINE_SEED,
        "seed_step": SEED_STEP,
        "n_fixtures": n_fixtures,
        "fixture_seeds": [f["seed"] for f in fixtures_out],
        "reversal_cases": reversal_cases,
        "replay_success_cases": replay_success_cases,
        "shared_schedule_cases": shared_schedule_cases,
        "unshared_schedule_witnesses": unshared_schedule_witnesses,
        "max_abs_replay_error": max_replay_error,
        "tolerance": SUCCESS_TOLERANCE,
        "fixtures": fixtures_out,
    }
