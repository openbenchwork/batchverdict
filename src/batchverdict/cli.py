"""Command-line interface for batchverdict."""

from __future__ import annotations

import argparse
import json

import numpy as np

from .core import (
    accuracy_for_schedule,
    exact_accuracy_bounds,
    exact_paired_difference_bounds,
    validate_schedule,
)
from .data import load_csv, write_csv
from .metrics import (
    replay_accuracy,
    replay_auroc,
    replay_f1,
    sensitivity_analysis,
)
from .stabilization import (
    detect_accuracy_instability,
    preprocess_predictions,
)


def _schedule_json(schedule) -> list[list[int]]:
    return [[int(a), int(b)] for a, b in schedule]


def parse_schedule(text: str, n: int):
    if text == "single":
        return validate_schedule([(0, n)], n)
    if text == "singletons":
        return validate_schedule([(i, i + 1) for i in range(n)], n)
    batches: list[tuple[int, int]] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(f"invalid batch {part!r}; expected start:end")
        start_s, end_s = part.split(":", 1)
        batches.append((int(start_s), int(end_s)))
    return validate_schedule(batches, n)


def _display_paths(paths: dict[str, np.ndarray]) -> dict[str, list[float]]:
    return {name: [float(v) for v in values] for name, values in paths.items()}


def _cmd_bounds(args: argparse.Namespace) -> int:
    labels, preds = load_csv(args.csv, label_col=args.label_col, pred_cols=args.pred_cols)
    per_model = {}
    for name, values in preds.items():
        bounds = exact_accuracy_bounds(values, labels)
        per_model[name] = {
            "n": bounds.n,
            "min_correct": bounds.min_correct,
            "max_correct": bounds.max_correct,
            "min_accuracy": bounds.min_accuracy,
            "max_accuracy": bounds.max_accuracy,
            "accuracy_variation": bounds.accuracy_range,
            "argmin_schedule": _schedule_json(bounds.argmin_schedule),
            "argmax_schedule": _schedule_json(bounds.argmax_schedule),
        }
    result: dict = {"file": str(args.csv), "n": int(labels.size), "models": per_model}
    if len(preds) >= 2:
        names = list(preds)
        paired = exact_paired_difference_bounds(preds[names[0]], preds[names[1]], labels)
        result["paired"] = {
            "model_a": names[0],
            "model_b": names[1],
            "shared_schedule": True,
            "min_diff_correct": paired.min_diff_correct,
            "max_diff_correct": paired.max_diff_correct,
            "min_difference": paired.min_difference,
            "max_difference": paired.max_difference,
            "difference_range": paired.difference_range,
            "argmin_schedule": _schedule_json(paired.argmin_schedule),
            "argmax_schedule": _schedule_json(paired.argmax_schedule),
        }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    labels, preds = load_csv(args.csv, label_col=args.label_col, pred_cols=args.pred_cols)
    columns: dict = {}
    any_unstable = False
    for name, raw_values in preds.items():
        values = (
            preprocess_predictions(raw_values, args.declared)
            if args.declared
            else np.asarray(raw_values, dtype=np.float64)
        )
        finding = detect_accuracy_instability(values, labels, tolerance=args.tolerance)
        columns[name] = {"declared": args.declared, **finding}
        any_unstable = any_unstable or finding["unstable"]
    result = {
        "file": str(args.csv),
        "n": int(labels.size),
        "check": "batch_schedule_accuracy_stability",
        "tolerance": args.tolerance,
        "unstable": bool(any_unstable),
        "columns": columns,
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 1 if any_unstable else 0


def _cmd_replay(args: argparse.Namespace) -> int:
    labels, preds = load_csv(args.csv, label_col=args.label_col, pred_cols=args.pred_cols)
    name = args.pred_cols[0] if args.pred_cols else next(iter(preds))
    values = (
        preprocess_predictions(preds[name], args.declared)
        if args.declared
        else preds[name]
    )
    schedule = parse_schedule(args.schedule, int(labels.size))
    if args.metric == "accuracy":
        score = replay_accuracy(values, labels, schedule)
        predicted = accuracy_for_schedule(values, labels, schedule)
        extra = {"predicted_accuracy": predicted, "abs_error": abs(score - predicted)}
    elif args.metric == "auroc":
        score = replay_auroc(values, labels, schedule)
        extra = {}
    else:
        score = replay_f1(values, labels, schedule)
        extra = {}
    result = {
        "file": str(args.csv),
        "pred_col": name,
        "declared": args.declared,
        "metric": args.metric,
        "schedule": _schedule_json(schedule),
        "score": score,
        **extra,
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def _cmd_sensitivity(args: argparse.Namespace) -> int:
    labels, preds = load_csv(args.csv, label_col=args.label_col, pred_cols=args.pred_cols)
    name = args.pred_cols[0] if args.pred_cols else next(iter(preds))
    values = preds[name]
    if args.declared:
        values = preprocess_predictions(values, args.declared)
    result = sensitivity_analysis(
        values,
        labels,
        n_schedules=args.schedules,
        seed=args.seed,
    )
    result["file"] = str(args.csv)
    result["pred_col"] = name
    result["declared"] = args.declared
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def _cmd_fix(args: argparse.Namespace) -> int:
    labels, preds = load_csv(args.csv, label_col=args.label_col, pred_cols=args.pred_cols)
    names = args.pred_cols or list(preds)
    fixed = {name: preprocess_predictions(preds[name], args.declared) for name in names}
    write_csv(args.out, labels, fixed)
    result = {
        "input": str(args.csv),
        "output": str(args.out),
        "declared": args.declared,
        "columns": names,
        "n": int(labels.size),
        "all_values_in_unit_interval": all(
            bool(np.all((v >= 0.0) & (v <= 1.0))) for v in fixed.values()
        ),
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="batchverdict",
        description="Bound and replay batch-partition effects in TorchMetrics binary evaluation.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    common_csv = argparse.ArgumentParser(add_help=False)
    common_csv.add_argument("--csv", required=True, help="Input CSV with header row")
    common_csv.add_argument("--label-col", default=None, help="Label column name")
    common_csv.add_argument(
        "--pred-col",
        dest="pred_cols",
        action="append",
        default=None,
        help="Prediction column (repeatable)",
    )

    p_bounds = sub.add_parser("bounds", parents=[common_csv])
    p_bounds.set_defaults(func=_cmd_bounds)

    p_check = sub.add_parser("check", parents=[common_csv])
    p_check.add_argument(
        "--declared",
        choices=["logits", "probabilities"],
        default=None,
        help="Apply explicit preprocessing before checking stability",
    )
    p_check.add_argument("--tolerance", type=float, default=1e-6)
    p_check.set_defaults(func=_cmd_check)

    p_replay = sub.add_parser("replay", parents=[common_csv])
    p_replay.add_argument("--metric", choices=["accuracy", "auroc", "f1"], default="accuracy")
    p_replay.add_argument(
        "--schedule",
        default="single",
        help="'single', 'singletons', or comma-separated start:end batches",
    )
    p_replay.add_argument(
        "--declared",
        choices=["logits", "probabilities"],
        default=None,
    )
    p_replay.set_defaults(func=_cmd_replay)

    p_sens = sub.add_parser("sensitivity", parents=[common_csv])
    p_sens.add_argument("--schedules", type=int, default=20)
    p_sens.add_argument("--seed", type=int, default=0)
    p_sens.add_argument(
        "--declared",
        choices=["logits", "probabilities"],
        default=None,
    )
    p_sens.set_defaults(func=_cmd_sensitivity)

    p_fix = sub.add_parser("fix", parents=[common_csv])
    p_fix.add_argument("--out", required=True, help="Output CSV path")
    p_fix.add_argument(
        "--declared",
        choices=["logits", "probabilities"],
        required=True,
        help="Declared input semantics; logits are explicitly sigmoided",
    )
    p_fix.set_defaults(func=_cmd_fix)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
