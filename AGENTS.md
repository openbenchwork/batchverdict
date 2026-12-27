# AGENTS.md — batchverdict

Project-local instructions. Workspace rules in `~/workspaces/AGENTS.md` still
apply; this project is a standalone public diagnostic tool, not part of `orb`,
`xrtm`, `ops` or OAMD.

## What this is

Exact attainable bounds and paired model-selection reversal witnesses for
batch-dependent TorchMetrics binary evaluation (auto logit->sigmoid per batch,
issue #2195), with replay-based AUROC/F1 sensitivity and explicit declared-logit
preprocessing.

## Commands

- `uv sync --locked` — install pinned environment (Python 3.12, torch 2.14.0+cpu,
  torchmetrics 1.8.2, numpy 2.2.6).
- `uv run pytest -q` — full suite (offline + live TorchMetrics markers).
- `uv run pytest -q -m "not live"` — offline unit tests only.
- `uv run pytest -q tests/issue_2195` — S1 reproduction test (exact gate command).
- `uv run python experiments/check_gate.py` — regenerate all gate evidence and
  `reports/gate.json`; exits nonzero if gate fails.
- `uv run python experiments/render_findings.py` — regenerate `reports/findings.md`.
- `uv run ruff check .` / `uv build` — lint/build.
- `make gate` / `make reports` — convenience wrappers.

## State and rules

- Pre-registered criteria live in `GATE.md` (copied from
  `proposals/batch-09-selected.md`). Do not weaken thresholds.
- Every observed value in `reports/gate.json` must come from real script/test
  runs; never hardcode expected observed outcomes.
- CPU-only synthetic predictions. No model weights, GPU, network services, paid
  APIs, or secrets. No automatic upstream issue/PR filing.
- Runtime/scratch artifacts go under ignored `.runtime/`; generated evidence is
  checked in under `reports/`. Do not hand-edit generated report numbers.
- Keep three deliverables distinct: exact DP bounds cover binary accuracy and
  paired accuracy difference; AUROC/F1 are replay-sampled sensitivity only.
- Paired guarantees always use one shared schedule for both models. Do not add
  model-specific schedules to reversal witnesses.
- The pinned affected release is `torchmetrics==1.8.2`; `tests/issue_2195` asserts
  this version.
- After changing report generators or code affecting reports, rerun
  `experiments/check_gate.py` and `experiments/render_findings.py` and commit the
  refreshed reports.

## Layout

- `src/batchverdict/core.py` — schedule validation, interval scoring, DP bounds,
  exhaustive enumeration, deterministic schedules.
- `src/batchverdict/metrics.py` — real TorchMetrics CPU replay + sensitivity.
- `src/batchverdict/stabilization.py` — preprocessing and stability detector.
- `src/batchverdict/reversals.py` — seeded ambiguous paired fixtures and
  shared-schedule reversal replay.
- `src/batchverdict/issue_2195.py` — #2195 reproducer.
- `src/batchverdict/data.py`, `cli.py` — CSV I/O, synthetic suites, CLI.
- `experiments/` — report generators; `check_gate.py` orchestrates fresh runs.
- `tests/` — unit, live, issue reproduction, gate evidence checks.
- `reports/` — checked-in evidence; `reports/gate.json` is the gate result.
