# Gate 4 run report

> **Later verification.** Gate 4 now has 95 tests across 23 cases after the early singleton addition. See the [alignment recheck](keyed-alignment.md#release-recheck). The results below describe the original run.

2026-12-21 local time, pre-commit Step 4 workspace, development build 0.1.0.dev0. Editable .venv on macOS arm64 CPU, Python 3.14.0, PF 1.8.0, unchanged [lock](../requirements-macos-arm64-py314.lock). [Daily fixture v1](../tests/conftest.py) with deterministic values and seed 42 for shuffles. No model training. [Data checks](../tests/test_data.py) and [split checks](../tests/test_split.py) ran outside the sandbox.

**Final result** — 94 Gate 4 variants across all 23 required cases, 66 regression checks, 160 passed in 6.20 s, 42 warnings, zero skips. The warning review repeated all 94 Gate 4 checks with 26 warnings including intentional unknown categories and short groups. PF also emitted a read-only array advisory tracked under ENV-002.

Daily conversion failed on pandas Day offsets and passed after using explicit units. PF's lagged real column name failed scikit-learn feature validation. The default scaler now uses the fitted source name during lag transformation. Invalid lag sources correctly propagated KeyError and the test expectation was corrected. See [Step 4 decisions](../IMPLEMENTATION_PLAN.md#10-phased-build-steps--verification-gates). No mandatory variants deferred. Prediction and evaluation here use complete observations for dataset checks only.

## Executions

Activate the project .venv. Run `pytest -q <selection> --junitxml=reports/<file> --tb=short --disable-warnings`. The review omitted the last two flags. Both files means `tests/test_data.py tests/test_split.py`. Each JUnit file records the result, timing and failure details for each executed variant.

| Evidence | Selection | Passed | Failed | Skipped |
|---|---|---:|---:|---:|
| [gate4-calendar.xml](gate4-calendar.xml) | Both files | 38 | 15 | 0 |
| [gate4-calendar-fixed.xml](gate4-calendar-fixed.xml) | Both files | 53 | 0 | 0 |
| [gate4-pf.xml](gate4-pf.xml) | tests/test_data.py | 47 | 1 | 0 |
| [gate4-lags.xml](gate4-lags.xml) | tests/test_data.py -k data14 | 1 | 0 | 0 |
| [gate4-split.xml](gate4-split.xml) | tests/test_split.py | 33 | 2 | 0 |
| [gate4-integration.xml](gate4-integration.xml) | Both files | 85 | 0 | 0 |
| [gate4.xml](gate4.xml) | Full suite | 160 | 0 | 0 |
| [gate4-review.xml](gate4-review.xml) | Both files | 94 | 0 | 0 |

## Verified variants

| Test ID and variant | Owner | Result | Observed duration | Evidence |
|---|---|---|---:|---|
| T-DATA-1 `shared` | Gate 4 | Pass | 0.003 s | [JUnit](gate4-review.xml) |
| T-DATA-2 / T-DATA-6 `6_roundtrip[min]` | Gate 4 | Pass | 0.001 s | [JUnit](gate4-review.xml) |
| T-DATA-2 / T-DATA-6 `6_roundtrip[15min]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-DATA-2 / T-DATA-6 `6_roundtrip[h]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-DATA-2 / T-DATA-6 `6_roundtrip[6h]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-DATA-2 / T-DATA-6 `6_roundtrip[D]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-DATA-2 / T-DATA-6 `6_roundtrip[2D]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-DATA-2 / T-DATA-6 `6_roundtrip[W-MON]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-DATA-2 / T-DATA-6 `6_roundtrip[MS]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-DATA-2 / T-DATA-6 `6_roundtrip[QS]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-DATA-2 / T-DATA-6 `6_roundtrip[QS-FEB]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-DATA-2 / T-DATA-6 `6_roundtrip[YS]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-DATA-2 / T-DATA-6 `6_roundtrip[YS-JUL]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-DATA-3 `frequency[None]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-DATA-3 `frequency[0D]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-DATA-3 `frequency[W]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-DATA-3 `frequency[W-XYZ]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-DATA-3 `frequency[2W-MON]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-DATA-3 `frequency[ME]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-DATA-3 `frequency[B]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-DATA-3 `frequency[2MS]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-DATA-3 `alignment[MS-2024-02-02]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-DATA-3 `alignment[W-MON-2024-01-02]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-DATA-3 `alignment[h-2024-01-01 01:01]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-DATA-3 `alignment[min-2024-01-01 00:00:00.001]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-DATA-3 `multiplier` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-DATA-4 `duplicate` | Gate 4 | Pass | 0.002 s | [JUnit](gate4-review.xml) |
| T-DATA-5 `timestamps[None]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-DATA-5 `timestamps[bad1]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-DATA-5 `timestamps[2024-01-01T00:00:00Z]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-DATA-7 `history` | Gate 4 | Pass | 0.008 s | [JUnit](gate4-review.xml) |
| T-DATA-8 `targets[explicit0]` | Gate 4 | Pass | 0.001 s | [JUnit](gate4-review.xml) |
| T-DATA-8 `targets[explicit1]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-DATA-8 `targets[explicit2]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-DATA-9 `normalizers` | Gate 4 | Pass | 0.026 s | [JUnit](gate4-review.xml) |
| T-DATA-10 `invalid[category-values0]` | Gate 4 | Pass | 0.013 s | [JUnit](gate4-review.xml) |
| T-DATA-10 `invalid[category-values1]` | Gate 4 | Pass | 0.012 s | [JUnit](gate4-review.xml) |
| T-DATA-10 `invalid[store-values2]` | Gate 4 | Pass | 0.011 s | [JUnit](gate4-review.xml) |
| T-DATA-10 `categories` | Gate 4 | Pass | 0.015 s | [JUnit](gate4-review.xml) |
| T-DATA-11 `identity[False]` | Gate 4 | Pass | 0.021 s | [JUnit](gate4-review.xml) |
| T-DATA-11 `identity[True]` | Gate 4 | Pass | 0.021 s | [JUnit](gate4-review.xml) |
| T-DATA-12 `integer[True-True]` | Gate 4 | Pass | 0.022 s | [JUnit](gate4-review.xml) |
| T-DATA-12 `integer[True-False]` | Gate 4 | Pass | 0.020 s | [JUnit](gate4-review.xml) |
| T-DATA-12 `integer[False-True]` | Gate 4 | Pass | 0.022 s | [JUnit](gate4-review.xml) |
| T-DATA-12 `integer[False-False]` | Gate 4 | Pass | 0.020 s | [JUnit](gate4-review.xml) |
| T-DATA-13 `fills[training-8]` | Gate 4 | Pass | 0.013 s | [JUnit](gate4-review.xml) |
| T-DATA-13 `fills[validation-17]` | Gate 4 | Pass | 0.012 s | [JUnit](gate4-review.xml) |
| T-DATA-14 `lags` | Gate 4 | Pass | 0.024 s | [JUnit](gate4-review.xml) |
| T-DATA-11 `new_combination` | Gate 4 | Pass | 0.024 s | [JUnit](gate4-review.xml) |
| T-DATA-11 `validation_only_groups` | Gate 4 | Pass | 0.014 s | [JUnit](gate4-review.xml) |
| T-DATA-7 `conflicting_settings[settings0]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-DATA-7 `conflicting_settings[settings1]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-DATA-7 `conflicting_settings[settings2]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-DATA-7 `conflicting_settings[settings3]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-DATA-7 `conflicting_settings[settings4]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-DATA-7 `conflicting_settings[settings5]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-DATA-9 `ordered_override` | Gate 4 | Pass | 0.013 s | [JUnit](gate4-review.xml) |
| T-DATA-10 `encoder_override` | Gate 4 | Pass | 0.001 s | [JUnit](gate4-review.xml) |
| T-SPLIT-6 `fraction[10-0.7-3-0]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-SPLIT-6 `fraction[10-0.7-3-37]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-SPLIT-6 `fraction[10-0.2-8-0]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-SPLIT-6 `fraction[10-0.2-8-37]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-SPLIT-6 `fraction[11-0.2-9-0]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-SPLIT-6 `fraction[11-0.2-9-37]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-SPLIT-6 `fraction[100-0.29-71-0]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-SPLIT-6 `fraction[100-0.29-71-37]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-SPLIT-6 `fraction[365-0.2-292-0]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-SPLIT-6 `fraction[365-0.2-292-37]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-SPLIT-6 `invalid[None]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-SPLIT-6 `invalid[0]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-SPLIT-6 `invalid[1]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-SPLIT-6 `invalid[-0.1]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-SPLIT-6 `invalid[1.1]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-SPLIT-6 `invalid[inf]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-SPLIT-6 `invalid[nan]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-SPLIT-6 `invalid[0.2]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-SPLIT-6 `dates[bad]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-SPLIT-6 `dates[2024-01-01]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-SPLIT-6 `dates[2024-01-05]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-SPLIT-6 `dates[2024-01-02 12:00]` | Gate 4 | Pass | 0.000 s | [JUnit](gate4-review.xml) |
| T-SPLIT-1 `rolling` | Gate 4 | Pass | 0.010 s | [JUnit](gate4-review.xml) |
| T-SPLIT-3 `grid` | Gate 4 | Pass | 0.019 s | [JUnit](gate4-review.xml) |
| T-SPLIT-4 `frozen[False]` | Gate 4 | Pass | 0.029 s | [JUnit](gate4-review.xml) |
| T-SPLIT-4 `frozen[True]` | Gate 4 | Pass | 0.031 s | [JUnit](gate4-review.xml) |
| T-SPLIT-5 `boundaries` | Gate 4 | Pass | 0.013 s | [JUnit](gate4-review.xml) |
| T-SPLIT-7 `coverage[0]` | Gate 4 | Pass | 0.025 s | [JUnit](gate4-review.xml) |
| T-SPLIT-7 `coverage[2]` | Gate 4 | Pass | 0.028 s | [JUnit](gate4-review.xml) |
| T-SPLIT-8 `singletons` | Gate 4 | Pass | 0.042 s | [JUnit](gate4-review.xml) |
| T-SPLIT-9 `lengths[True-tft]` | Gate 4 | Pass | 0.027 s | [JUnit](gate4-review.xml) |
| T-SPLIT-9 `lengths[True-deepar]` | Gate 4 | Pass | 0.026 s | [JUnit](gate4-review.xml) |
| T-SPLIT-9 `lengths[False-tft]` | Gate 4 | Pass | 0.017 s | [JUnit](gate4-review.xml) |
| T-SPLIT-9 `lengths[False-deepar]` | Gate 4 | Pass | 0.017 s | [JUnit](gate4-review.xml) |
| T-SPLIT-10 `publication` | Gate 4 | Pass | 0.016 s | [JUnit](gate4-review.xml) |
| T-SPLIT-7 `lag_threshold` | Gate 4 | Pass | 0.023 s | [JUnit](gate4-review.xml) |
