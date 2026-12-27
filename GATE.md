# BatchVerdict pre-registered gate

Copied verbatim from `proposals/batch-09-selected.md` (batchverdict section) before implementation.
No threshold was weakened.

## Success criteria

- S1: pytest tests/issue_2195 produces BinaryAUROC difference >=0.25 between two batch schedules using identical ordered predictions on pinned affected TorchMetrics release.
- S2: bounds.json exact agreement between dynamic programming and exhaustive enumeration of all permitted contiguous partitions for accuracy and paired accuracy differences across 100 deterministic datasets of 6–12 samples.
- S3: replay extremal schedules from 100 additional datasets through actual TorchMetrics; all 200 scores match predicted within 1e-6.
- S4: on 30 independently seeded ambiguous paired fixtures, >=20 cases where winning model changes under a shared legal batch schedule; both schedules replay successfully in TorchMetrics.
- S5: across 100 declared-logit cases + 100 probability controls, explicit preprocessing leaves accuracy variation <=1e-6 across 20 schedules per case; zero false instability findings on probability controls.

## Kill criteria

- Kill: exhaustive enumeration contradicts bounds; paired winner reversal requires different schedules for two models; project reduces to duplicate of metric-diff's diagnosis functionality.

## Exact automated checks and pinned environment

Pinned environment: Python 3.12, torch==2.14.0 (CPU wheel), torchmetrics==1.8.2 (affected release), numpy, pytest, ruff.

| Criterion | Exact command | Evidence artifact |
|---|---|---|
| S1 | `pytest -q tests/issue_2195` | `reports/s1_issue_2195.json` (also asserted by test) |
| S2 | `python experiments/check_gate.py` (runs `experiments/run_bounds.py`) | `reports/bounds.json` |
| S3 | `python experiments/check_gate.py` (runs `experiments/run_replay.py`) | `reports/replay.json` |
| S4 | `python experiments/check_gate.py` (runs `experiments/run_reversals.py`) | `reports/reversals.json` |
| S5 | `python experiments/check_gate.py` (runs `experiments/run_stabilization.py`) | `reports/stabilization.json` |
| Kill checks | `python experiments/check_gate.py` | `reports/gate.json` |

`reports/gate.json` is generated only from real runs of the commands above; no expected outcome is hardcoded.

## Post-release distribution (not part of gate)

Public repo `openbenchwork/batchverdict`, CI green, tag/release `v0.1.0` only if the gate passes.
