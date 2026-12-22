# Gate 6 and core Release 1

> **Later verification.** The core suite grew from 210 to 217 tests. Both installations passed all 217. See the [alignment recheck](keyed-alignment.md#release-recheck). The results below describe the original run.

2026-12-22 local time, pre-commit Step 6 workspace. Core wheel `dist/tm_predictor-0.1.0-py3-none-any.whl` built locally and not published. SHA-256 `96ea5afdba1bd068e569c4e53cfb8354c60f49c71fd587e068e0619ae37d3b3e`.

**Pass.** All 210 cases and variants passed separately on the editable installation and on the wheel. No failures, errors or skips in either final run. Each reported 491 warnings. Prior warnings include Lightning device, loader and serialization advisories, upstream deprecations, a read-only NumPy advisory and expected short-series exclusions. The combined refit intentionally omits validation. See the [issue history](../IMPLEMENTATION_STATUS.md#issues).

## Scope

macOS 26.6.2 (25G83), arm64, CPython 3.14.0, CPU. [Platform lock](../requirements-macos-arm64-py314.lock) including torch 2.16.0, PyTorch Forecasting 1.8.0, Lightning 2.6.6, Optuna and optuna-integration 4.9.0 and MLflow 3.18.2. T-PKG-1 checked every lock pin on both final runs. Both pip checks passed. No accelerator, alternative platform or other Python version is claimed. No promotion benchmark was run. TFT remains default. The installed core wheel excludes the custom transformer. Test the core artifact separately when introducing Release 2.

[Gate 6 fixtures](../tests/test_tuner.py) use [daily v2](../tests/conftest.py), seed 42, one CPU thread and the [registered model](../tests/registry_fixture.py) with independent metric instances. Earlier fixtures and seeds remain as recorded in the Gate 1–5 reports. Controlled TFT scores replace the validation monitor for the ranking and tracking tests. They verify selection rules and do not measure model quality.

## Execution history

| Evidence | Scope | Passed | Failed | Skipped |
|---|---|---:|---:|---:|
| [Initial](gate6-first.xml) | Tuning and tracking | 3 | 6 | 0 |
| [Scheduler correction](gate6-scheduler.xml) | Tuning and tracking | 7 | 2 | 0 |
| [Component gate](gate6-components.xml) | Includes all-pruned regression | 10 | 0 | 0 |
| [Development](gate6-development.xml) | Gates 1–6 editable, 23.26 s | 210 | 0 | 0 |
| [Wheel](gate6-wheel.xml) | Gates 1–6 isolated, 24.91 s | 210 | 0 | 0 |

The first run caught Lightning rejecting PF's empty scheduler configuration and the ranking fixture changing the score after Lightning had collected it. The second exposed a shared stateful default metric across repeated custom model construction. The combined training path now keeps PF's optimizer without the validation scheduler. The fixture supplies the controlled score at logging time and allocates a fresh loss per instance. The last component run passed before building the wheel. [Implementation decisions](../IMPLEMENTATION_PLAN.md#10-phased-build-steps--verification-gates) include the reason for using a shared Optuna objective.

## Gate 6 variants

Each linked XML file records elapsed times for each variant, including the earlier gate reruns.

| Test ID and variant | Owner | Result | Observed result | Evidence |
|---|---|---|---|---|
| T-TUNE-2 controlled TFT | Gate 6 | Pass | Both trials ran 5 epochs. Width 4 achieved loss 1 at epoch 2. Fresh initial weights matched the seeded start and differed from trained weights. Refit ran 3 epochs and reloaded successfully. | [Wheel](gate6-wheel.xml) |
| T-TUNE-3 combined | Gate 6 | Pass | All 21 original rows used once, gap preserved, second store reassessed with center 64.5. No validation callbacks, loader or scheduler. | [Wheel](gate6-wheel.xml) |
| T-TUNE-3 train | Gate 6 | Pass | Same 13 retained training rows in the search and refit. Validation index remained 14. | [Wheel](gate6-wheel.xml) |
| T-TUNE-4 tracked TFT | Gate 6 | Pass | Two finished SQLite runs matched trial identity, seed, budget, width, loss and epoch. No refit requested. | [Wheel](gate6-wheel.xml) |
| T-TUNE-5 TFT | Gate 6 | Pass | Attention head count routed. First trial pruned and second won. | [Wheel](gate6-wheel.xml) |
| T-TUNE-5 registered | Gate 6 | Pass | Width routed and pruning verified. | [Wheel](gate6-wheel.xml) |
| T-TUNE-5 DeepAR | Gate 6 | Pass | Recurrent layer count routed and pruning verified. | [Wheel](gate6-wheel.xml) |
| T-TUNE-5 Baseline | Gate 6 | Pass | Zero calls to objective and training. | [Wheel](gate6-wheel.xml) |
| T-TUNE-5 rejection | Gate 6 | Pass | DeepAR rejected the TFT-only argument. | [Wheel](gate6-wheel.xml) |
| T-TUNE-5 all pruned | Gate 6 | Pass | Previous model preserved. MLflow recorded KILLED without a winning metric. | [Wheel](gate6-wheel.xml) |
| T-REL-1 editable | Gate 6 | Pass | Default TFT, DeepAR, Baseline and registration verified with earlier gates. | [Development](gate6-development.xml) |
| T-REL-1 wheel | Gate 6 | Pass | Isolated package path and distribution files checked. No encoder_decoder or transformer dependency. | [Wheel](gate6-wheel.xml) |

## Reproduction

Native CPU runs used approved execution outside the sandbox. The package index was unreachable during the clean installation. The offline wheelhouse used local pip cache archives matched by normalized distribution name, exact pinned version and compatible wheel tag for every one of the 110 dependencies. No installed packages were copied. Use a compatible local wheelhouse in `WHEELHOUSE`, or omit the two offline options on the lock install when the package index is available.

```sh
source .venv/bin/activate
lock=requirements-macos-arm64-py314.lock
# The earlier component attempts used the same command with distinct JUnit filenames.
pytest -q tests/test_tuner.py --junitxml=reports/gate6-components.xml --tb=short --disable-warnings
python -m pip wheel --no-build-isolation --no-deps --no-index -w dist .
python -m pip install --no-deps --no-build-isolation --no-index -e .
python -m pip check
TM_VERIFY_LOCK="$lock" pytest -q --junitxml=reports/gate6-development.xml --tb=short --disable-warnings
root="$PWD"
work=$(mktemp -d)
python -m venv "$work/clean"
"$work/clean/bin/python" -m pip install --no-index --find-links="$WHEELHOUSE" -r "$lock"
"$work/clean/bin/python" -m pip install --no-index --no-deps dist/tm_predictor-0.1.0-py3-none-any.whl
"$work/clean/bin/python" -m pip check
mkdir "$work/tests"
cp tests/*.py "$work/tests/"
cp "$lock" "$work/"
cd "$work"
TM_VERIFY_LOCK="$lock" TM_VERIFY_CORE_WHEEL=1 clean/bin/python -I -m pytest -q tests --junitxml="$root/reports/gate6-wheel.xml" --tb=short --disable-warnings
```

The README Baseline and tuning examples were also executed consecutively with the isolated wheel, one CPU thread and a temporary SQLite database. Baseline returned 20 at each horizon and reopened identically. The example study completed two trials, refit the selected TFT and returned finite scores.
