# Changelog

## v0.1.0 — 2026-12-27

- Initial public release of **BatchVerdict** (Apache-2.0).
- Reproduces TorchMetrics #2195 per-batch logit auto-normalization on pinned
  `torchmetrics==1.8.2`: BinaryAUROC difference 1.0 between two schedules with
  identical ordered predictions.
- Implements exact O(n²) dynamic programming bounds for binary accuracy and
  paired accuracy differences over all contiguous batch partitions, with
  exhaustive-enumeration validation across 100 deterministic datasets (56,992
  partitions, zero mismatches).
- Adds native TorchMetrics CPU replay of extremal schedules (200/200 scores
  within 1e-6) and deterministic ambiguous paired fixtures demonstrating 30/30
  model-selection reversals on shared legal schedules.
- Adds explicit declared-logit/probability preprocessing and whole-partition
  stability diagnostics: 100 logit cases + 100 probability controls × 20
  schedules show zero accuracy variation after preprocessing and zero false
  instability findings on controls.
- Adds replay-sampled sensitivity analysis for BinaryAUROC and BinaryF1Score
  (reported as sampled ranges, not exact bounds), CSV CLI (`bounds`, `check`,
  `fix`, `replay`, `sensitivity`), deterministic report generators, checked-in
  JSON evidence, and CI offline/live jobs with gate freshness verification.
- Pre-registered gate passed (`reports/gate.json`: all S1–S5 pass, K1–K3 not
  triggered).
