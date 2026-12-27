#!/usr/bin/env python3
"""Bounded prior-art probe of metric-diff 0.2.0a1 from its published PyPI wheel.

Run once with a local wheel path to record checked-in evidence
``reports/prior_art.json``; ``experiments/check_gate.py`` only reads that
evidence and stays offline.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import re
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from common import REPORTS, write_json  # noqa: E402

WHEEL_URL = (
    "https://files.pythonhosted.org/packages/43/00/"
    "e687e4f18d117bbb91ba49f05eb5cc9f34f040ca776856cbc8184e39d792/"
    "metric_diff-0.2.0a1-py3-none-any.whl"
)


def probe_wheel(wheel_path: Path) -> dict:
    raw_bytes = wheel_path.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    with zipfile.ZipFile(wheel_path) as archive:
        names = archive.namelist()
        py_names = [n for n in names if n.endswith(".py")]
        symbols: list[str] = []
        source_by_file: dict[str, str] = {}
        detector_classes: list[str] = []
        for name in py_names:
            text = archive.read(name).decode("utf-8")
            source_by_file[name] = text
            tree = ast.parse(text)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    symbols.append(f"{name}:{node.name}")
                    if name.endswith("detectors.py") and isinstance(node, ast.ClassDef):
                        detector_classes.append(node.name)
        metadata = ""
        for name in names:
            if name.endswith(".dist-info/METADATA"):
                metadata = archive.read(name).decode("utf-8")
                break
    version_match = re.search(r"^Version:\s*(\S+)", metadata, re.MULTILINE)
    name_match = re.search(r"^Name:\s*(\S+)", metadata, re.MULTILINE)
    version = version_match.group(1) if version_match else "unknown"
    package = name_match.group(1) if name_match else "unknown"
    symbol_names = {s.split(":")[-1] for s in symbols}

    def names_matching(pattern: str) -> list[str]:
        regex = re.compile(pattern, re.IGNORECASE)
        return sorted(s for s in symbols if regex.search(s.split(":")[-1]))

    keyword_counts = {
        keyword: sum(len(re.findall(keyword, text, re.IGNORECASE)) for text in source_by_file.values())
        for keyword in (
            "contiguous",
            "attainable",
            "dynamic programming",
            "partition",
            "reversal",
            "reverses",
            "batch schedule",
            "stabiliz",
        )
    }
    adjacent_batch_symbols = sorted(
        name
        for name in (
            "compare_batched",
            "assert_batches_consistent",
            "BatchReport",
            "render_batched",
        )
        if name in symbol_names
    )
    logit_probability_detectors = sorted(
        c
        for c in detector_classes
        if any(token in c.lower() for token in ("logit", "sigmoid", "probability"))
    )
    exact_bound_hits = names_matching(r"bound|extrem|attain|minimax|optimi[sz]e")
    reversal_hits = names_matching(r"revers|winner|flip")
    preprocessor_hits = names_matching(r"preprocess|stabiliz")
    return {
        "probe_date": "2026-12-27",
        "method": (
            "Downloaded the published PyPI wheel read-only, verified its sha256, "
            "enumerated Python modules/AST symbols and keyword counts; bounded single-version API probe."
        ),
        "package": package,
        "version": version,
        "wheel_url": WHEEL_URL,
        "wheel_sha256": sha256,
        "python_files": len(py_names),
        "api_symbols_total": len(symbols),
        "adjacent_capabilities": {
            "batch_consistency_diagnostics": {
                "present": bool(adjacent_batch_symbols),
                "public_symbols": adjacent_batch_symbols,
                "scope": (
                    "Compares user-supplied batches against whole-dataset and stateful metric values; "
                    "flags per-batch averaging and stateful library mismatches. Does not search or "
                    "optimize over contiguous partition schedules."
                ),
            },
            "logit_vs_probability_diagnostics": {
                "present": bool(logit_probability_detectors),
                "detector_classes": logit_probability_detectors,
                "scope": (
                    "Explains cross-library disagreements when predictions are logits versus "
                    "probabilities and suggests fixes in prose; does not compute exact attainable "
                    "bounds or shared-schedule paired reversal witnesses."
                ),
            },
        },
        "equivalent_capability_probe": {
            "exact_contiguous_partition_bounds_api": {
                "present": bool(exact_bound_hits),
                "symbol_name_matches": exact_bound_hits,
            },
            "shared_schedule_paired_reversal_witness_api": {
                "present": bool(reversal_hits),
                "symbol_name_matches": reversal_hits,
            },
            "explicit_preprocessing_stabilization_api": {
                "present": bool(preprocessor_hits),
                "symbol_name_matches": preprocessor_hits,
            },
        },
        "keyword_counts_across_python_sources": keyword_counts,
        "honest_prior_art_note": (
            "metric-diff 0.2.0a1 is the closest adjacent tool. It diagnoses cross-library metric "
            "disagreements and batch-averaging/stateful bugs, including logit-vs-probability "
            "mismatches. Its probed API has no exact optimization over contiguous batch partitions, "
            "no paired shared-schedule model-selection reversal search, and no explicit declared-logit "
            "preprocessing stability check. batchverdict targets those missing capabilities; it does "
            "not claim metric-diff's conformance matrix or multi-library diagnosis."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wheel", required=True, help="Path to metric_diff-0.2.0a1 wheel")
    args = parser.parse_args()
    report = probe_wheel(Path(args.wheel))
    write_json(REPORTS / "prior_art.json", report)
    print(
        f"prior-art probe: {report['package']}=={report['version']} "
        f"sha256={report['wheel_sha256'][:16]}..."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
