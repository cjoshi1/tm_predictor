# Gate 5 run report

> **Later verification.** Gate 5 now has 45 tests across 28 cases after the alignment additions. See the [alignment recheck](keyed-alignment.md#release-recheck). The results below describe the original run.

2026-12-22 local time. Step 5 pre-commit workspace, 0.1.0.dev0, macOS arm64 CPU, CPython 3.14.0, PF 1.8.0, torch 2.16.0 and Lightning 2.6.6. Unchanged [platform lock](../requirements-macos-arm64-py314.lock). Native runs used the editable .venv outside the sandbox. [Daily fixture v2](../tests/conftest.py) uses seed 42 and one torch thread. DeepAR comparisons reset seed 77 or 42 with 20 samples and batch size 8. Fresh-process checks use isolated Python, exact weights and keys and forecast tolerances rtol 1e-5 and atol 1e-6.

**Final CPU suite** — 199 passed in 18.55 seconds, 364 warnings and zero skips. All 27 Gate 5 cases passed in 39 variants. No benchmark or accelerator result claimed. Warnings include Lightning module serialization, device and loader advisories, upstream deprecations, expected exclusions and unknown categories, the existing PF read-only array warning and torch backend notices.

T-E2E-2 used alternating sales of 20 and 30 with a matching scheduled covariate, 80 days, 25% validation, TFT hidden size 4, learning rate 0.02, batch size 16 and six epochs. MAE on the same first validation batch fell from 4.59410667 to 0.05428473. This is a synthetic learning check. See the final JUnit suite properties.

Three initial single-series TFT tests failed on CPU LSTM primitive creation. The targeted retry without oneDNN passed all three. The regression suite also checks complete future-only groups and re-saving a restored model. [Implementation decisions](../IMPLEMENTATION_PLAN.md#10-phased-build-steps--verification-gates) describe the result objects, inference and checkpoint behavior.

## Executions

Activate .venv and run `pytest -q <selection> --junitxml=reports/<file> --tb=short --disable-warnings`. The warning review omitted the last two flags. Select files under tests/ using the prefix test_ and suffix .py. Integration includes predictor, inference, evaluation and fresh_process. The XML files record each executed variant and failure.

| Evidence | Selection | Passed | Failed | Skipped |
|---|---|---:|---:|---:|
| [gate5-models.xml](gate5-models.xml) | predictor | 4 | 3 | 0 |
| [gate5-tft.xml](gate5-tft.xml) | predictor -k 'e2e5 or e2e9' | 3 | 0 | 0 |
| [gate5-inference.xml](gate5-inference.xml) | inference, evaluation | 20 | 0 | 0 |
| [gate5-learning.xml](gate5-learning.xml) | predictor, model_registry | 66 | 0 | 0 |
| [gate5-fresh.xml](gate5-fresh.xml) | fresh_process | 5 | 0 | 0 |
| [gate5-integration.xml](gate5-integration.xml) | Integration | 37 | 0 | 0 |
| [gate5-warnings.xml](gate5-warnings.xml) | predictor, inference, evaluation | 32 | 0 | 0 |
| [gate5.xml](gate5.xml) | Full suite | 199 | 0 | 0 |

## Verified variants

| Test ID and variant | Owner | Result | Observed duration | Evidence |
|---|---|---|---:|---|
| T-EVAL-1, T-EVAL-2, T-EVAL-3 `scores` | Gate 5 | Pass | 0.008 s | [JUnit](gate5.xml) |
| T-EVAL-4 `filled` | Gate 5 | Pass | 0.064 s | [JUnit](gate5.xml) |
| T-EVAL-5 `points` | Gate 5 | Pass | 0.033 s | [JUnit](gate5.xml) |
| T-EVAL-6 `coverage` | Gate 5 | Pass | 0.027 s | [JUnit](gate5.xml) |
| T-EVAL-2 `multiloss_weights` | Gate 5 | Pass | 0.060 s | [JUnit](gate5.xml) |
| T-SAVE-1, T-SAVE-2, T-SAVE-3 `trained[tft]` | Gate 5 | Pass | 2.256 s | [JUnit](gate5.xml) |
| T-SAVE-1, T-SAVE-2, T-SAVE-3 `trained[deepar]` | Gate 5 | Pass | 2.133 s | [JUnit](gate5.xml) |
| T-SAVE-5 `custom` | Gate 5 | Pass | 2.115 s | [JUnit](gate5.xml) |
| T-SAVE-6 `baseline[False]` | Gate 5 | Pass | 1.879 s | [JUnit](gate5.xml) |
| T-SAVE-6 `baseline[True]` | Gate 5 | Pass | 1.881 s | [JUnit](gate5.xml) |
| T-SAVE-1 `resave_after_prediction` | Gate 5 | Pass | 0.108 s | [JUnit](gate5.xml) |
| T-INF-1 `placeholders` | Gate 5 | Pass | 0.044 s | [JUnit](gate5.xml) |
| T-INF-2 `invariance[tft-3]` | Gate 5 | Pass | 0.134 s | [JUnit](gate5.xml) |
| T-INF-2 `invariance[deepar-3]` | Gate 5 | Pass | 0.098 s | [JUnit](gate5.xml) |
| T-INF-2 `invariance[deepar-4]` | Gate 5 | Pass | 0.096 s | [JUnit](gate5.xml) |
| T-INF-3 `coverage` | Gate 5 | Pass | 0.024 s | [JUnit](gate5.xml) |
| T-INF-4 `known` | Gate 5 | Pass | 0.032 s | [JUnit](gate5.xml) |
| T-INF-5 `unknowns` | Gate 5 | Pass | 0.066 s | [JUnit](gate5.xml) |
| T-INF-6 `keys[True]` | Gate 5 | Pass | 0.029 s | [JUnit](gate5.xml) |
| T-INF-6 `keys[False]` | Gate 5 | Pass | 0.029 s | [JUnit](gate5.xml) |
| T-INF-7 `threshold[0]` | Gate 5 | Pass | 0.041 s | [JUnit](gate5.xml) |
| T-INF-7 `threshold[3]` | Gate 5 | Pass | 0.046 s | [JUnit](gate5.xml) |
| T-INF-8 `gap` | Gate 5 | Pass | 0.020 s | [JUnit](gate5.xml) |
| T-INF-9 `variable[0-tft]` | Gate 5 | Pass | 0.148 s | [JUnit](gate5.xml) |
| T-INF-9 `variable[0-deepar]` | Gate 5 | Pass | 0.177 s | [JUnit](gate5.xml) |
| T-INF-9 `variable[7-tft]` | Gate 5 | Pass | 0.152 s | [JUnit](gate5.xml) |
| T-INF-9 `variable[7-deepar]` | Gate 5 | Pass | 0.132 s | [JUnit](gate5.xml) |
| T-INF-3 `future_only` | Gate 5 | Pass | 0.022 s | [JUnit](gate5.xml) |
| T-INF-1 `negative_relu` | Gate 5 | Pass | 0.013 s | [JUnit](gate5.xml) |
| T-E2E-1 `baseline[targets0]` | Gate 5 | Pass | 0.044 s | [JUnit](gate5.xml) |
| T-E2E-1 `baseline[targets1]` | Gate 5 | Pass | 0.046 s | [JUnit](gate5.xml) |
| T-E2E-3 `deepar[targets0]` | Gate 5 | Pass | 0.094 s | [JUnit](gate5.xml) |
| T-E2E-3 `deepar[targets1]` | Gate 5 | Pass | 0.101 s | [JUnit](gate5.xml) |
| T-E2E-5 `tft[None]` | Gate 5 | Pass | 0.042 s | [JUnit](gate5.xml) |
| T-E2E-5 `tft[levels1]` | Gate 5 | Pass | 0.041 s | [JUnit](gate5.xml) |
| T-E2E-9 `integer` | Gate 5 | Pass | 0.063 s | [JUnit](gate5.xml) |
| T-E2E-2 `improvement` | Gate 5 | Pass | 0.150 s | [JUnit](gate5.xml) |
| T-E2E-6 `affine` | Gate 5 | Pass | 0.030 s | [JUnit](gate5.xml) |
| T-E2E-8 `registered` | Gate 5 | Pass | 0.035 s | [JUnit](gate5.xml) |
