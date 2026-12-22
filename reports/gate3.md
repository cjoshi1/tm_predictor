# Gate 3 run report

2026-12-21 local time, uncommitted Step 3 workspace, 0.1.0.dev0. Editable .venv on macOS arm64 CPU, Python 3.14.0, PF 1.8.0, unchanged [platform lock](../requirements-macos-arm64-py314.lock). [Registry fixture v1](../tests/test_model_registry.py) uses 24 sequential observations and seed 42 for TFT construction. Configuration checks are deterministic.

```sh
source .venv/bin/activate
pytest -q tests/test_model_registry.py --junitxml=reports/gate3-initial.xml --tb=short --disable-warnings
pytest -q --junitxml=reports/gate3.xml --tb=short --disable-warnings
```

Native execution outside sandbox. Initial 51 passed with 3 warnings. The first XML was renamed after execution. After adding singleton, malformed lag and factory signature regressions, all 66 passed in 7.99 seconds with 17 warnings, including 56 registry tests and 10 earlier checks. No failures or skips. See §5 of the implementation plan for the added known-real flag.

T-REG-2 uses direct settings, trial kwargs, real PF datasets and serialized PF parameter round trips. Full wrapper and Optuna workflows belong to later gates. T-REG-6 verifies settings on an instantiated TFT. T-REG-7 covers registration without training.

| Case and variant | Owner | Result | Observation | Evidence |
|---|---|---|---|---|
| T-REG-1 distribution | Gate 3 | Pass | 0.001 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-2 deepar[none-setup] | Gate 3 | Pass | 0.001 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-2 deepar[none-trial] | Gate 3 | Pass | 0.001 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-2 deepar[none-dataset] | Gate 3 | Pass | 0.035 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-2 deepar[none-reload] | Gate 3 | Pass | 0.005 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-2 deepar[unknown-setup] | Gate 3 | Pass | 0.000 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-2 deepar[unknown-trial] | Gate 3 | Pass | 0.000 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-2 deepar[unknown-dataset] | Gate 3 | Pass | 0.019 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-2 deepar[unknown-reload] | Gate 3 | Pass | 0.005 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-2 deepar[lag1-setup] | Gate 3 | Pass | 0.000 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-2 deepar[lag1-trial] | Gate 3 | Pass | 0.000 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-2 deepar[lag1-dataset] | Gate 3 | Pass | 0.005 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-2 deepar[lag1-reload] | Gate 3 | Pass | 0.005 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-2 deepar[lag2-setup] | Gate 3 | Pass | 0.000 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-2 deepar[lag2-trial] | Gate 3 | Pass | 0.000 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-2 deepar[lag2-dataset] | Gate 3 | Pass | 0.005 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-2 deepar[lag2-reload] | Gate 3 | Pass | 0.005 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-2 deepar[lag3-setup] | Gate 3 | Pass | 0.001 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-2 deepar[lag3-trial] | Gate 3 | Pass | 0.000 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-2 deepar[lag3-dataset] | Gate 3 | Pass | 0.005 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-2 deepar[lag3-reload] | Gate 3 | Pass | 0.005 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-2 deepar[lag4-setup] | Gate 3 | Pass | 0.000 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-2 deepar[lag4-trial] | Gate 3 | Pass | 0.000 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-2 deepar[lag4-dataset] | Gate 3 | Pass | 0.005 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-2 deepar[lag4-reload] | Gate 3 | Pass | 0.005 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-2 deepar[equal-setup] | Gate 3 | Pass | 0.000 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-2 deepar[equal-trial] | Gate 3 | Pass | 0.000 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-2 deepar[equal-dataset] | Gate 3 | Pass | 0.005 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-2 deepar[equal-reload] | Gate 3 | Pass | 0.005 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-2 deepar[unequal-setup] | Gate 3 | Pass | 0.000 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-2 deepar[unequal-trial] | Gate 3 | Pass | 0.000 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-2 deepar[unequal-dataset] | Gate 3 | Pass | 0.005 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-2 deepar[unequal-reload] | Gate 3 | Pass | 0.005 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-2 deepar[omitted-setup] | Gate 3 | Pass | 0.000 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-2 deepar[omitted-trial] | Gate 3 | Pass | 0.000 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-2 deepar[omitted-dataset] | Gate 3 | Pass | 0.004 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-2 deepar[omitted-reload] | Gate 3 | Pass | 0.004 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-2 tft_short_lag | Gate 3 | Pass | 0.000 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-3 lengths[False] | Gate 3 | Pass | 0.005 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-3 lengths[True] | Gate 3 | Pass | 0.001 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-4 order_and_dimensions | Gate 3 | Pass | 0.001 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-4 invalid_losses | Gate 3 | Pass | 0.001 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-5 roles[static_categoricals] | Gate 3 | Pass | 0.000 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-5 roles[static_reals] | Gate 3 | Pass | 0.000 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-5 roles[time_varying_known_categoricals] | Gate 3 | Pass | 0.000 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-5 roles[time_varying_known_reals] | Gate 3 | Pass | 0.000 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-5 roles[time_varying_unknown_categoricals] | Gate 3 | Pass | 0.000 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-5 roles[time_varying_unknown_reals] | Gate 3 | Pass | 0.000 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-5 baseline | Gate 3 | Pass | 0.000 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-6 routing | Gate 3 | Pass | 0.013 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-7 custom | Gate 3 | Pass | 0.000 s | [gate3-initial.xml](gate3-initial.xml) |
| T-REG-1 distribution | Gate 3 | Pass | 0.001 s | [gate3.xml](gate3.xml) |
| T-REG-2 deepar[none-setup] | Gate 3 | Pass | 0.001 s | [gate3.xml](gate3.xml) |
| T-REG-2 deepar[none-trial] | Gate 3 | Pass | 0.001 s | [gate3.xml](gate3.xml) |
| T-REG-2 deepar[none-dataset] | Gate 3 | Pass | 0.007 s | [gate3.xml](gate3.xml) |
| T-REG-2 deepar[none-reload] | Gate 3 | Pass | 0.005 s | [gate3.xml](gate3.xml) |
| T-REG-2 deepar[unknown-setup] | Gate 3 | Pass | 0.000 s | [gate3.xml](gate3.xml) |
| T-REG-2 deepar[unknown-trial] | Gate 3 | Pass | 0.000 s | [gate3.xml](gate3.xml) |
| T-REG-2 deepar[unknown-dataset] | Gate 3 | Pass | 0.006 s | [gate3.xml](gate3.xml) |
| T-REG-2 deepar[unknown-reload] | Gate 3 | Pass | 0.005 s | [gate3.xml](gate3.xml) |
| T-REG-2 deepar[lag1-setup] | Gate 3 | Pass | 0.000 s | [gate3.xml](gate3.xml) |
| T-REG-2 deepar[lag1-trial] | Gate 3 | Pass | 0.000 s | [gate3.xml](gate3.xml) |
| T-REG-2 deepar[lag1-dataset] | Gate 3 | Pass | 0.007 s | [gate3.xml](gate3.xml) |
| T-REG-2 deepar[lag1-reload] | Gate 3 | Pass | 0.005 s | [gate3.xml](gate3.xml) |
| T-REG-2 deepar[lag2-setup] | Gate 3 | Pass | 0.000 s | [gate3.xml](gate3.xml) |
| T-REG-2 deepar[lag2-trial] | Gate 3 | Pass | 0.000 s | [gate3.xml](gate3.xml) |
| T-REG-2 deepar[lag2-dataset] | Gate 3 | Pass | 0.005 s | [gate3.xml](gate3.xml) |
| T-REG-2 deepar[lag2-reload] | Gate 3 | Pass | 0.005 s | [gate3.xml](gate3.xml) |
| T-REG-2 deepar[lag3-setup] | Gate 3 | Pass | 0.001 s | [gate3.xml](gate3.xml) |
| T-REG-2 deepar[lag3-trial] | Gate 3 | Pass | 0.001 s | [gate3.xml](gate3.xml) |
| T-REG-2 deepar[lag3-dataset] | Gate 3 | Pass | 0.005 s | [gate3.xml](gate3.xml) |
| T-REG-2 deepar[lag3-reload] | Gate 3 | Pass | 0.005 s | [gate3.xml](gate3.xml) |
| T-REG-2 deepar[lag4-setup] | Gate 3 | Pass | 0.001 s | [gate3.xml](gate3.xml) |
| T-REG-2 deepar[lag4-trial] | Gate 3 | Pass | 0.000 s | [gate3.xml](gate3.xml) |
| T-REG-2 deepar[lag4-dataset] | Gate 3 | Pass | 0.005 s | [gate3.xml](gate3.xml) |
| T-REG-2 deepar[lag4-reload] | Gate 3 | Pass | 0.005 s | [gate3.xml](gate3.xml) |
| T-REG-2 deepar[equal-setup] | Gate 3 | Pass | 0.001 s | [gate3.xml](gate3.xml) |
| T-REG-2 deepar[equal-trial] | Gate 3 | Pass | 0.000 s | [gate3.xml](gate3.xml) |
| T-REG-2 deepar[equal-dataset] | Gate 3 | Pass | 0.005 s | [gate3.xml](gate3.xml) |
| T-REG-2 deepar[equal-reload] | Gate 3 | Pass | 0.005 s | [gate3.xml](gate3.xml) |
| T-REG-2 deepar[unequal-setup] | Gate 3 | Pass | 0.000 s | [gate3.xml](gate3.xml) |
| T-REG-2 deepar[unequal-trial] | Gate 3 | Pass | 0.000 s | [gate3.xml](gate3.xml) |
| T-REG-2 deepar[unequal-dataset] | Gate 3 | Pass | 0.005 s | [gate3.xml](gate3.xml) |
| T-REG-2 deepar[unequal-reload] | Gate 3 | Pass | 0.005 s | [gate3.xml](gate3.xml) |
| T-REG-2 deepar[omitted-setup] | Gate 3 | Pass | 0.000 s | [gate3.xml](gate3.xml) |
| T-REG-2 deepar[omitted-trial] | Gate 3 | Pass | 0.000 s | [gate3.xml](gate3.xml) |
| T-REG-2 deepar[omitted-dataset] | Gate 3 | Pass | 0.004 s | [gate3.xml](gate3.xml) |
| T-REG-2 deepar[omitted-reload] | Gate 3 | Pass | 0.004 s | [gate3.xml](gate3.xml) |
| T-REG-2 tft_short_lag | Gate 3 | Pass | 0.000 s | [gate3.xml](gate3.xml) |
| T-REG-3 lengths[False] | Gate 3 | Pass | 0.003 s | [gate3.xml](gate3.xml) |
| T-REG-3 lengths[True] | Gate 3 | Pass | 0.001 s | [gate3.xml](gate3.xml) |
| T-REG-4 order_and_dimensions | Gate 3 | Pass | 0.001 s | [gate3.xml](gate3.xml) |
| T-REG-4 invalid_losses | Gate 3 | Pass | 0.001 s | [gate3.xml](gate3.xml) |
| T-REG-5 roles[static_categoricals] | Gate 3 | Pass | 0.001 s | [gate3.xml](gate3.xml) |
| T-REG-5 roles[static_reals] | Gate 3 | Pass | 0.000 s | [gate3.xml](gate3.xml) |
| T-REG-5 roles[time_varying_known_categoricals] | Gate 3 | Pass | 0.000 s | [gate3.xml](gate3.xml) |
| T-REG-5 roles[time_varying_known_reals] | Gate 3 | Pass | 0.000 s | [gate3.xml](gate3.xml) |
| T-REG-5 roles[time_varying_unknown_categoricals] | Gate 3 | Pass | 0.000 s | [gate3.xml](gate3.xml) |
| T-REG-5 roles[time_varying_unknown_reals] | Gate 3 | Pass | 0.000 s | [gate3.xml](gate3.xml) |
| T-REG-5 baseline | Gate 3 | Pass | 0.000 s | [gate3.xml](gate3.xml) |
| T-REG-6 routing | Gate 3 | Pass | 0.010 s | [gate3.xml](gate3.xml) |
| T-REG-7 custom | Gate 3 | Pass | 0.000 s | [gate3.xml](gate3.xml) |
| T-REG-4 singleton_container | Gate 3 | Pass | 0.004 s | [gate3.xml](gate3.xml) |
| T-REG-2 invalid_lags[lags0] | Gate 3 | Pass | 0.000 s | [gate3.xml](gate3.xml) |
| T-REG-2 invalid_lags[lags1] | Gate 3 | Pass | 0.000 s | [gate3.xml](gate3.xml) |
| T-REG-2 invalid_lags[lags2] | Gate 3 | Pass | 0.000 s | [gate3.xml](gate3.xml) |
| T-REG-6 factory_signature | Gate 3 | Pass | 0.000 s | [gate3.xml](gate3.xml) |
