# Implementation status

**Gate 6 passed. Core Release 1 built locally.** Next begin the ordered custom architecture substeps for [Gate 7](TEST_PLAN.md#gate-7), starting with the feature schema and adapter. Follow the [implementation plan](IMPLEMENTATION_PLAN.md#10-phased-build-steps--verification-gates).

**Current core suite** — [217 pytest tests across 13 files](TEST_PLAN.md#core-test-inventory) cover 69 acceptance cases. The [latest full runs](reports/keyed-alignment.md#release-recheck) passed 217/217 on each installation with no skips. Session entries below retain their original run counts.

| Step | Scope | Gate |
|---|---|---|
| 1 | Environment and packaging | [Passed twice](reports/gate1.md) |
| 2 | Mirrored APIs | [Passed](reports/gate2.md) |
| 3 | Registry | [Passed](reports/gate3.md) |
| 4 | Data pipeline | [Passed](reports/gate4.md) |
| 5 | Predictor and persistence | [Passed](reports/gate5.md) |
| 6 | Tuning, tracking and core release | [Passed](reports/gate6.md) |
| 7 | TMTransformer | Pending |
| 8 | Documentation and full release | Pending |

Benchmark promotion is separate. The ten design decisions remain documented in the plans. Their implementation tests belong to later gates.

## Session log

Step 1 established AGENTS.md, packaging, README, .gitignore, the dependency lock and four native integration tests. Both editable .venv and clean .venv-replay passed 4/4 with no skips. Python 3.14.0, macOS arm64 CPU, PF 1.8.0, torch 2.16.0, Lightning 2.6.6, Optuna and integration 4.9.0, MLflow 3.18.2. No accelerator or other platform verified. No 3.13 fallback needed. Network installation and native CPU tests used approved execution outside the sandbox.

Step 2 exposed the four low-level modules. [Gate 2](reports/gate2.md) passed 6/6 with no skips outside the sandbox after a sandbox native import abort. No dependency or environment changes. ENV-001 remains under monitoring.

Step 3 added model registration, lookup and shared compatibility checks. [Gate 3](reports/gate3.md) passed 56/56 registry checks and 10 earlier checks with no skips. Verified trial settings, supplied PF datasets and serialized parameter round trips at validator level. Wrapper training and restoration remain at Gate 5, tuning at Gate 6. Added the known-real capability in §5. No environment or dependency changes. ENV-001 remains under monitoring.

Step 4 added calendar conversion, chronological splitting, frozen PF dataset preparation, request-local group identities and coverage and filled-label reports. [Gate 4](reports/gate4.md) passed all 94 data and split variants. Full suite 160 passed, 42 warnings, no skips. No dependency, lock or environment changes. ENV-001 remains under monitoring. Native tests ran outside the sandbox. Predictor placeholders and bundle restoration remain at Gate 5.

Step 5 added TMPredictor, safe future preparation, per-KPI evaluation and native bundles. [Gate 5](reports/gate5.md) verified all 27 required cases across 39 variants including isolated-process reloads. Full CPU suite 199 passed, 364 warnings, zero skips. Native tests ran outside the sandbox on the existing .venv. No lock, environment or dependency changes. The registered Gate 3 fixture now has a trainable head shared with Gate 5. ENV-001 and ENV-002 remain under monitoring. Accelerator behavior remains unverified.

Step 6 added Optuna search, pruning, optional MLflow tracking and fresh combined or train-only refitting. [Gate 6 and Release 1](reports/gate6.md) passed 10 component variants before the build. Both the editable and clean wheel runs passed 210/210 with zero skips, 491 warnings each. Both pip checks and the installed README examples passed. Updated the editable package version from 0.1.0.dev0 to 0.1.0. No dependency or lock changes. The clean install used an isolated temporary environment with all 110 locked dependencies from local wheel archives after index DNS failure. CPU macOS arm64 only. No publication or promotion. ENV-001 and ENV-002 remain under monitoring. Retain the core wheel for the separate Release 1 exclusion check at Gate 8.

2026-12-22 [Gates 4–6 alignment recheck](reports/keyed-alignment.md) after the catalogue extension. All 7 new checks passed on the unmodified package. Strengthened the older comparisons to use full keys, verify single- and multi-KPI DeepAR actuals against source data, and check the full series/horizon/KPI set and independent SMAPE. All 12 focused variants passed. The editable and isolated 0.1.0 wheel suites each passed 217/217 with 547 warnings and no skips. Original reports preserved. No production, environment or dependency changes. Gates 4–6 remain passed. Gate 7 remains next.

Documentation follow-up verified all 23 Gate 4 and 28 Gate 5 case IDs against the implementation plan and checked both gates’ file lists against disk. Updated the catalogue map and criteria to match the [alignment recheck](reports/keyed-alignment.md). No code, test or environment changes. Gate 7 remains next.

[Early singleton diagnostic](reports/keyed-alignment.md#early-singleton-diagnostic) passed 7/7. PF filtered the early row before encoding. No unknown-category error, source change or environment change. Gate 7 remains next.

Test inventory review confirmed that pytest collection matches both full [alignment recheck](reports/keyed-alignment.md) reports file by file. Gate 4 now has 95 tests and Gate 5 has 45. Documentation only. No new issues or environment changes. Gate 7 remains next.

Core Release 1 initial commit preparation for GitHub main. The locked development suite passed 217/217 again in 22.30 seconds with 547 warnings and no skips. See the [full release recheck](reports/keyed-alignment.md#release-recheck). Removed local machine identifiers and home-directory names from JUnit reports before sharing. No dependency or environment changes. The wheel remains a local build artifact. Gate 7 remains next.

## Issues

No blocking bugs carried over. Preserve resolved entries and add evidence as work proceeds.

| ID | Severity | First seen | Issue | Blocks gate | Status and resolution | Regression test |
|---|---|---|---|---|---|---|
| ENV-001 | Low | Step 1 | MLflow uses the deprecated SQLAlchemy noload strategy | No | Monitor on dependency refresh. Readback passed on the lock. | T-TRACK-1 |
| REG-001 | Low | Step 3 | PF treats a singleton target list as multi-target while TFT infers sizes by count | No | Resolved by checking container type and directing automatic TFT sizing to scalar target names. | test_reg4_singleton_container |
| DATA-001 | Medium | Step 4 | pandas rejected Day offset conversion | No | Resolved with explicit interval units and multiplier. | test_data2_6_roundtrip |
| DATA-002 | Medium | Step 4 | scikit-learn rejected PF lagged covariate names | No | Resolved with source-name adapter on the default lag scaler. | test_data14_lags |
| DATA-003 | Low | Step 4 | Invalid lag test expected AssertionError | No | Corrected test to require PF's original KeyError. | test_split7_coverage |
| ENV-002 | Low | Step 4 | PF encoders.py converts a read-only NumPy array to a torch tensor | No | Monitor on dependency refresh. No mutation observed. | test_data9_normalizers |
| INF-001 | Medium | Step 5 | Single-series TFT CPU LSTM failed to create a oneDNN primitive | No | Resolved with a scoped retry without oneDNN on that error. Recheck on torch refresh. | test_e2e5_tft, test_e2e9_integer |
| INF-002 | Medium | Step 5 | A group with only future rows has no safe placeholder source | No | Exclude before PF construction and retain in the coverage report. | test_inf3_future_only |
| TUNE-001 | Medium | Step 6 | PF returns an empty scheduler dict when patience is disabled and Lightning rejects it | No | Preserve the PF optimizer and omit validation-dependent scheduling for combined fits. | test_tune2_best_epoch, test_tune3_rows |
| TUNE-002 | Low | Step 6 | Controlled fixture changed validation metrics too late | No | Supply the fixture score at logging time before checkpoint and pruning callbacks. | test_tune4_tracking |
| TUNE-003 | Medium | Step 6 | Repeated custom model construction inherited a stateful default loss | No | Create a fresh metric in each registered test model instance. | test_tune3_rows, test_tune5_spaces |
| ENV-003 | Low | Step 6 | Package index DNS unavailable | No | Offline clean install succeeded using compatible cached wheels for all lock pins. Network availability unverified. | T-PKG-1, T-REL-1 |
| TEST-001 | Low | Gate 5 recheck | Sorting prediction values could hide swapped forecast keys | No | Compare unique full forecast keys for TFT and DeepAR and check source actuals independently. | test_inf2_invariance, test_inf2_keyed, test_eval7_actuals, test_e2e3_deepar |
