# BatchVerdict methodology

## 1. Behavior being modeled

In the pinned affected release (`torchmetrics==1.8.2`), binary classification
functions route floating-point predictions through
`torchmetrics.utilities.compute.normalize_logits_if_needed(preds, "sigmoid")`
inside each metric `update()` call. For CPU tensors the helper applies
`torch.sigmoid` to the entire batch if any value satisfies `p < 0` or `p > 1`;
otherwise it leaves the batch unchanged.

`BinaryAccuracy` then compares against `threshold=0.5` using strict `>`.
`BinaryAUROC` stores normalized values and labels for ROC computation after all
batches, and `BinaryF1Score` accumulates thresholded confusion statistics. Because
normalization is decided per `update()` call, splitting the same ordered
predictions into different contiguous batches can change:

1. whether a batch is sigmoided at all;
2. the relative ordering of normalized and unnormalized values across batches
   (affecting AUROC);
3. the thresholded classes and confusion counts (affecting accuracy and F1).

The `experiments/check_gate.py` S1 reproduction uses identical ordered
predictions `[-2, -2, -2, 0.1]`, labels `[0, 0, 0, 1]`: one batch applies sigmoid
to all four values, whereas `[[0, 3], [3, 4]]` leaves `0.1` raw, flipping the
positive's ranking and yielding BinaryAUROC 1.0 versus 0.0 on real TorchMetrics.

## 2. Schedules and exact interval scoring

A **schedule** is an ordered partition of `range(n)` into contiguous non-empty
batches `[(s0, e0), (s1, e1), ...]` with `s0 = 0`, `s_{k+1} = e_k`, `e_last = n`.
There are `2^(n-1)` such schedules. `validate_schedule` enforces contiguity,
non-emptiness, ordering and coverage.

For a batch interval `[i, j)`, let `T(i,j)` be true when at least one raw
prediction in that interval is outside `[0, 1]`. For finite predictions (away
from the tiny float32 rounding boundary at zero):

- If `T(i,j)` is false, TorchMetrics classifies sample `k` as `1` iff
  `p_k > 0.5`.
- If `T(i,j)` is true, TorchMetrics applies sigmoid to every element and
  classifies sample `k` as `1` iff `sigmoid(p_k) > 0.5`, equivalent to
  `p_k > 0`.

For each model, correctness indicator arrays `raw_correct[k]` and
`sig_correct[k]` and trigger indicators `trigger[k]` are precomputed. Prefix sums
give the interval correct count in O(1):

```
C(i, j) = (sig_prefix[j] - sig_prefix[i])   if trigger_count(i, j) > 0
          (raw_prefix[j] - raw_prefix[i])   otherwise
```

Total correct count for a schedule is `sum C(s_k, e_k)`, and binary accuracy is
`correct / n` (the accumulator denominator is total sample count; the numerator
is the sum of per-batch correct counts). `experiments/run_bounds.py` additionally
verifies that for every contiguous interval, `C(i, j)` equals the integer count
recovered from a real `BinaryAccuracy` metric call on that interval (0 mismatches
across all 100 datasets × 2 models).

## 3. Dynamic programming and exhaustive enumeration

For one model, `dp_min[j]` / `dp_max[j]` are the minimum/maximum correct counts
over contiguous partitions of the prefix `[0, j)`:

```
dp_min[0] = 0
dp_min[j] = min_{0 <= i < j} (dp_min[i] + C(i, j))
dp_max[j] = max_{0 <= i < j} (dp_max[i] + C(i, j))
```

Back-pointers reconstruct argmin/argmax schedules. Complexity is O(n²) time and
O(n) memory (plus prefix sums). Bounds are exact because every contiguous
partition ends with a last batch `[i, n)` and every prefix is itself optimally
partitioned by the same recurrence.

For paired accuracy difference `acc_A - acc_B` on a **shared** schedule, the last
batch contributes `C_A(i, j) - C_B(i, j)` and the same recurrence applies to
differences. Note that each model's interval trigger is computed from that model's
predictions, while the batch boundaries remain identical for both models.

Exhaustive enumeration visits all `2^(n-1)` partitions to compute min/max
accuracy and paired differences. In `run_bounds.py`, exhaustive values are built
from TorchMetrics-derived interval tables, while DP uses the analytic rule. For
100 deterministic datasets with `n = 6 + (i mod 7)` (each n from 6 to 12 appears),
all 56,992 partitions are enumerated; integer counts, exact rational values and
floats agree with DP with zero discrepancies, and DP's reconstructed schedules
achieve the claimed bounds under the TorchMetrics-derived tables.

## 4. Native replay (S3)

`run_replay.py` generates 100 additional deterministic datasets (`n` 6–12,
mixed in-range/out-of-range predictions, at least one of each). For each, DP
returns min/max accuracy and the corresponding schedules. Both schedules are
replayed through fresh `BinaryAccuracy` metric objects using actual `update()`
calls on contiguous slices. All 200 scores match the predicted exact values
within `1e-6`; the observed maximum error is stored in `reports/replay.json`.

## 5. Ambiguous paired fixtures and shared-schedule reversals (S4)

Each of 30 fixtures uses an independent seed
`20261227 + index * 7919`, with `index = 0..29`. For a seed, a deterministic
`random.Random` stream proposes labels and two models' predictions (`n` in 8–12)
mixing out-of-range logits and in-range values. A proposal is accepted as
**deliberately ambiguous** only if:

1. exact paired difference bounds strictly straddle zero
   (`min_diff < 0 < max_diff`), so both models can win under some legal shared
   schedule; and
2. the single-batch baseline has a strict, non-tied winner.

Given acceptance, the extremal schedule with the opposite sign to the baseline
difference is selected. Because both models are evaluated on exactly that same
schedule object, the witness uses one shared legal batch schedule. `run_reversals.py`
replays baseline and reversal schedules for both models through real
`BinaryAccuracy`, checks prediction agreement within `1e-6`, and verifies the
strict winner changes. All 30 fixtures produce shared-schedule reversals
(acceptance took at most 6 attempts per seed; mean 1.83).

## 6. Explicit preprocessing and stability check (S5)

`preprocess_predictions(preds, "logits")` applies a numerically stable sigmoid
to **every** value, including values that happen to lie inside `[0, 1]` and would
otherwise be ambiguous to TorchMetrics' range heuristic. It returns float32
values in `[0, 1]`. `preprocess_predictions(preds, "probabilities")` validates the
`[0, 1]` range and returns values unchanged (float32). Once all predictions lie in
`[0, 1]`, TorchMetrics never triggers per-batch sigmoid; each sample's threshold
decision is independent of batch membership, so binary accuracy is invariant
across all schedules.

`run_stabilization.py` generates:

- 100 deterministic declared-logit cases (mixed in-range and out-of-range values,
  `n` 8–12);
- 100 probability controls (`n` 8–12, all values in `[0.02, 0.98]`).

For each of the 200 cases, explicit preprocessing is followed by 20 deterministic
distinct legal schedules replayed through real `BinaryAccuracy` (4,000 metric
replays). The observed variation is zero in every case. The instability detector
`detect_accuracy_instability` uses the exact whole-partition accuracy range and
flags 0/100 probability controls (zero false findings); before explicit
preprocessing, 100/100 logit cases are unstable under the exact bounds.

## 7. Replay-based sensitivity for BinaryAUROC and BinaryF1Score

`metrics.sensitivity_analysis` replays 20 deterministic legal schedules per
dataset through real `BinaryAccuracy`, `BinaryAUROC` and `BinaryF1Score` metric
objects and reports observed min/max/range. Unlike accuracy, these ranges are
**sampled observations**, not exact attainable bounds over all partitions. In
`reports/sensitivity.json`, 20 datasets show observed maximum ranges of 0.5556
(accuracy), 0.5000 (AUROC) and 0.8571 (F1), with 19/20 datasets varying.

## 8. Gate implementation

`experiments/check_gate.py` executes the reproduction, bounds, replay, reversal
and stabilization scripts plus `pytest -q tests/issue_2195` as fresh
subprocesses, reads the generated JSON artifacts and `reports/prior_art.json`,
evaluates the pre-registered S1–S5 thresholds and K1–K3 kill conditions, and
writes `reports/gate.json`. It stores no hardcoded observed success values.

Kill criteria are locally evaluated as follows:

- **K1** (exhaustive enumeration contradicts bounds): triggered if any DP-vs-
  exhaustive accuracy/paired mismatch, float mismatch, analytic-vs-TorchMetrics
  interval mismatch, or non-zero maximum absolute discrepancy appears.
- **K2** (paired winner reversal requires different schedules for two models):
  triggered if any unshared-schedule witness is found or if reversal cases exist
  with zero shared-schedule cases.
- **K3** (reduces to duplicate of metric-diff's diagnosis functionality): triggered
  if the bounded probe of metric-diff 0.2.0a1 finds an equivalent exact-bounds,
  shared-reversal or preprocessing-stabilization API, or if BatchVerdict produces
  no unique capability evidence.

All tests and experiments are deterministic CPU runs; reports are canonicalized
to 9 decimal places and written atomically. CI regenerates the reports and checks
that checked-in `reports/gate.json` is fresh (`git diff --exit-code
reports/gate.json` after regeneration).
