"""Shared helpers for deterministic report generation."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def _canonicalize(obj: Any, float_digits: int = 9) -> Any:
    if isinstance(obj, dict):
        return {str(k): _canonicalize(v, float_digits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_canonicalize(v, float_digits) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        value = float(obj)
        rounded = round(value, float_digits)
        return 0.0 if rounded == 0 else rounded
    if isinstance(obj, float):
        rounded = round(obj, float_digits)
        return 0.0 if rounded == 0 else rounded
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _canonicalize(obj.tolist(), float_digits)
    return obj


def write_json(path: Path, data: dict, *, float_digits: int = 9) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        _canonicalize(data, float_digits), indent=2, sort_keys=True, ensure_ascii=True
    ) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(payload, encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def schedule_json(schedule) -> list[list[int]]:
    return [[int(a), int(b)] for a, b in schedule]
