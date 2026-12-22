# Gates 4–6 forecast alignment recheck

2026-12-22 local time, pre-commit workspace, Release 1 version 0.1.0. The [original core build](gate6.md) and all 16 Python package files match byte for byte. Wheel SHA-256 `96ea5afdba1bd068e569c4e53cfb8354c60f49c71fd587e068e0619ae37d3b3e`. macOS 26.6.2 arm64 CPU, CPython 3.14.0 and the [existing platform lock](../requirements-macos-arm64-py314.lock). The previous reports describe the earlier catalogue. This supplement covers the revised cases.

The [alignment fixture v1](../tests/test_alignment.py) uses 23 series, uneven endpoints, a missing second forecast timestamp in s03, shuffle seed 3, batch size 4 and H=3. The source reference expands daily rows and forward fills inside each series independently. Prediction excludes s03 because it requires every horizon row. Evaluation includes s03. The [early singleton](../tests/test_split_singleton.py) predates the history retained for validation. The predictor fixture seeds Lightning with 42. DeepAR reference comparisons reset the torch seed to 77 and lag invariance uses 42 with 20 samples.

## Targeted evidence

The [initial 7 cases](gate6-alignment.xml) passed before additional test edits. The older T-INF-2 assertion compared sorted values and could miss a swap. The final assertions compare unique full keys, check the expected product of series, horizons and KPIs, include independent SMAPE, and compare both DeepAR target configurations to source actuals.

| Test ID and variant | Owner | Result | Observation | Evidence |
|---|---|---|---|---|
| T-SPLIT-8 early singleton | Gate 4 | Pass | Training and validation both disclose exclusion. | [JUnit](gate6-keyed.xml) |
| T-EVAL-7 Baseline | Gate 5 | Pass | 138 labels and series-specific last values agree. | [JUnit](gate6-keyed.xml) |
| T-EVAL-7 TFT | Gate 5 | Pass | 138 labels and all three per-horizon scores agree. | [JUnit](gate6-keyed.xml) |
| T-EVAL-7 and T-E2E-3 DeepAR | Gate 5 | Pass | 69 labels and all three per-horizon scores agree. | [JUnit](gate6-keyed.xml) |
| T-EVAL-7 Echo actuals | Gate 5 | Pass | 69 labels and scores agree with the daily reference. | [JUnit](gate6-keyed.xml) |
| T-EVAL-7 Echo dates | Gate 5 | Pass | Matched 69 evaluation and 66 prediction prices by store and date. | [JUnit](gate6-keyed.xml) |
| T-INF-2 shuffled TFT | Gate 5 | Pass | 66 blank-future forecasts agree by full key. | [JUnit](gate6-keyed.xml) |
| T-INF-2 TFT lag 3 | Gate 5 | Pass | Placeholder invariance by full key. | [JUnit](gate6-keyed.xml) |
| T-INF-2 DeepAR lag 3 | Gate 5 | Pass | Placeholder invariance by full key. | [JUnit](gate6-keyed.xml) |
| T-INF-2 DeepAR lag 4 | Gate 5 | Pass | Placeholder invariance by full key. | [JUnit](gate6-keyed.xml) |
| T-E2E-3 DeepAR single KPI | Gate 5 | Pass | Source actuals and native PF quantiles agree. | [JUnit](gate6-keyed.xml) |
| T-E2E-3 DeepAR two KPIs | Gate 5 | Pass | Both sources and native PF quantiles agree. | [JUnit](gate6-keyed.xml) |

## Commands

Run the two targeted selections with the project .venv. For the installed wheel, copy the current tests into a fresh directory and use the isolated Release 1 environment from the [original build procedure](gate6.md).

```sh
source .venv/bin/activate
pytest -q tests/test_split_singleton.py tests/test_alignment.py --junitxml=reports/gate6-alignment.xml --tb=short --disable-warnings
pytest -q tests/test_split_singleton.py tests/test_alignment.py tests/test_inference.py::test_inf2_invariance tests/test_predictor.py::test_e2e3_deepar --junitxml=reports/gate6-keyed.xml --tb=short --disable-warnings
root="$PWD"
export TM_VERIFY_LOCK="$root/requirements-macos-arm64-py314.lock"
.venv/bin/python -m pytest -q --junitxml=reports/gate6-keyed-development.xml --tb=short --disable-warnings
run=$(mktemp -d)
mkdir "$run/tests"
cp tests/*.py "$run/tests/"
cd "$run"
TM_VERIFY_CORE_WHEEL=1 "$wheel_env/bin/python" -I -m pytest -q tests --junitxml="$root/reports/gate6-keyed-wheel.xml" --tb=short --disable-warnings
```

## Release recheck

[Editable installation](gate6-keyed-development.xml) passed 217/217 in 21.66 seconds. [Isolated wheel](gate6-keyed-wheel.xml) passed 217/217 in 22.00 seconds. Both runs recorded 547 warnings, zero errors, zero failures and zero skips. The original Release 1 platform claim remains unchanged. No production code, environment, dependency or lock changes.

## Early singleton diagnostic

[Seven-case rerun](early-singleton-trace.xml) on the same development environment passed 7/7 with 42 warnings. A process-local trace printed the minimum prediction index, earliest input index and stores at entry to PF 1.8.0 `TimeSeriesDataSet._preprocess_data` before delegating unchanged. Training received `0, 0, ['a']`. Validation received `14, 10, ['a']`. PF filters before preprocessing at `data/timeseries/_timeseries.py` lines 621–632. The singleton at index 0 therefore requires no validation encoder entry. The full source frame remains available for exclusion reporting.
