# Test plan for `tm_predictor`

Use this catalogue to decide when each [implementation step](IMPLEMENTATION_PLAN.md#10-phased-build-steps--verification-gates) is complete. The [implementation plan](IMPLEMENTATION_PLAN.md) defines the public API, data rules and release process. The [custom architecture](custom_architecture_recommendation.md) defines the model and tensor contracts.

**Execution status.** See [implementation status](IMPLEMENTATION_STATUS.md) for completed gates and linked run reports. Keep results in a separate run report using the [evidence format](#run-evidence). A documented case alone provides no evidence of a pass.

## Core test inventory

Gates 1–6 define **69 acceptance cases**. Pytest collects **217 tests across 13 files**. Parameterized variants count separately, and a single test can verify several case IDs. Each test counts once under its owning gate. Future gates and benchmarks are outside this total.

| Gate | Acceptance cases | Pytest tests | Cumulative tests |
|---|---:|---:|---:|
| 1 | 4 | 4 | 4 |
| 2 | 2 | 6 | 10 |
| 3 | 7 | 56 | 66 |
| 4 | 23 | 95 | 161 |
| 5 | 28 | 45 | 206 |
| 6 | 5 | 11 | 217 |
| **Total** | **69** | **217** | |

Run `pytest --collect-only -qq` in the project environment for counts by file. The [alignment recheck](reports/keyed-alignment.md#release-recheck) added one Gate 4 test and six Gate 5 tests to the original 210-test suite.

## Gate map

Each case belongs to the gate containing its row. Run every applicable case before closing that gate. A release reruns earlier checks without changing ownership. Benchmark cases have a separate owner and cannot block either release.

| Owner | What the checks establish | Main test files under `tests/` |
|---|---|---|
| [Gate 1](#gate-1) | Reproducible environment and upstream integration | `test_environment.py` |
| [Gate 2](#gate-2) | Public imports and exact re-exports | `test_imports.py` |
| [Gate 3](#gate-3) | Model lookup and capability validation | `test_model_registry.py` |
| [Gate 4](#gate-4) | Prepared data, calendar, rolling splits and coverage | `test_data.py`, `test_split.py`, `test_split_singleton.py` |
| [Gate 5](#gate-5) | Core pipelines, inference, evaluation and restoration | `test_alignment.py`, `test_predictor.py`, `test_inference.py`, `test_evaluation.py`, `test_fresh_process.py` |
| [Gate 6](#gate-6) | Tuning, tracking and Release 1 | `test_tuner.py`, `test_release.py` |
| [Gate 7](#gate-7) | Custom model correctness and integration | `test_transformer_model.py`, `test_pipeline_transformer.py`, `test_fresh_process.py`, `test_tuner.py` |
| [Gate 8](#gate-8) | Compatibility, documentation and Release 2 | `test_compatibility.py`, `test_release.py` |
| [Promotion](#promotion) | Benchmark execution and eligibility to replace TFT | `benchmark/` |

## Test conventions

- Keep the catalogue ID with each test function or parameterized case. Record the variant separately, for example the model, target count or device. Preserve IDs across revisions. Gaps in numbering reflect retired requirements.
- Use `unit` for isolated checks, `integration` for component interactions and `slow` for controlled training. Run `device` cases on the hardware being claimed. Keep `benchmark` runs outside default correctness CI. A slow correctness case still belongs to its gate.
- Use independent fixtures in `tests/conftest.py`, tiny deterministic data and temporary directories for files, checkpoints and MLflow. Set seeds with `lightning.pytorch.seed_everything`. CPU is the reference. Keep numerical tensors in float32 and category IDs in int64.
- For invariance and reload checks, use the same inputs in evaluation mode with frozen preprocessing. Compare forecast keys and saved state exactly. Compare floating predictions with `torch.testing.assert_close` at `rtol=1e-5`, `atol=1e-6`. Reset the seed immediately before each sampled forecast and fix its sample count.
- For negative tests, assert the expected exception and the relevant field, model, group or invalid value in the message. Use `IncompatibleModelError` for model capability violations and `ValueError` for invalid data or split arguments. Distinguish an empty eligible set from invalid data and missing outputs.
- Here `P` is history length, `H` forecast length, `K` target count and `B` batch size. A forecast key consists of the full group key, origin, forecast timestamp, horizon and KPI. Use counts and keys calculated from the fixture to check PF output.

## Gate 1

**Environment and dependencies** · Implementation plan §9. Start on macOS arm64 with Python 3.14 and PF 1.8.0. If blocked, record the cause and verify the Python 3.13 fallback. These checks use upstream APIs before the wrapper exists.

| ID | Type | Exercise | Required result |
|---|---|---|---|
| T-PKG-1 | integration | Install the full dependency set in a clean environment. Repeat from the versioned lock after the initial checks. | Imports work, the locked versions match, and all Gate 1 checks pass on both installations. |
| T-SAVE-4 | integration | Save a tiny native PF model with Lightning and restore a trusted checkpoint through the concrete class. | Dataset parameters and weights survive. CPU predictions agree within tolerance. |
| T-TUNE-1 | integration | Run one deterministic Optuna trial with `PyTorchLightningPruningCallback` and a threshold the fixture crosses. | The trial reaches `PRUNED` with intermediate values recorded. |
| T-TRACK-1 | integration | Log a known metric through Lightning’s MLflow logger to a temporary local store. | Reading back the same run returns the expected metric and value. |

## Gate 2

**Mirrored low-level APIs** · Implementation plan §1.1. Only modules introduced by this step are required.

| ID | Type | Exercise | Required result |
|---|---|---|---|
| T-PKG-2 | unit | Compare every mirrored class to its PF export, including `TimeSeriesDataSet` and `pytorch_forecasting.models.nn.MultiEmbedding`. | Each pair passes Python object identity (`is`). |
| T-PKG-3 | unit | Import the public data, loss, metric and neural network modules in a clean interpreter using only `tm_predictor` imports. Repeat in reverse order. | Both runs succeed without circular dependencies or caller imports of PF. |

## Gate 3

**Registry and validation** · Implementation plan §5. Check rejected configurations before training or dataset construction. Exercise the registered model through the wrapper at Gate 5.

| ID | Type | Exercise | Required result |
|---|---|---|---|
| T-REG-1 | unit | Give DeepAR a quantile loss and then a compatible distribution loss. | Reject the quantile loss and accept the distribution loss. |
| T-REG-2 | unit | For DeepAR with `H=3`, test extra unknowns, no lags, lags 1–4 individually, and equal or mismatched KPI lag sets (including one omitted target). Repeat validation for tuning, supplied datasets and reload. | Accept no lags or identical sets containing only lags ≥ 3. Reject extra unknowns, short lags and unequal sets with `IncompatibleModelError` before construction where applicable. Lag errors identify DeepAR, targets, sets and H. |
| T-REG-3 | unit | Vary prediction length with multivariate and otherwise compatible univariate distribution losses. | Enforce constant prediction length for the multivariate case. Accept valid variable lengths for the compatible case. |
| T-REG-4 | unit | Vary inner `MultiLoss` components, target count, weight count and output dimensions. | Reject mismatches and incompatible inner losses. Accept ordered valid configurations. |
| T-REG-5 | unit | Supply disallowed categorical or numerical covariates to a restricted model, including Baseline. | Reject unsupported roles. Accept the plain target-only Baseline configuration. |
| T-REG-6 | unit | Pass a supported model-specific keyword and then a misspelled or unused one, including through `**kwargs`. | Route the valid argument and reject the unused one with its model and name. |
| T-REG-7 | unit | Register a small test model, retrieve it by identifier and inspect its capabilities. | Lookup returns the registered class, listing includes its identifier, and validation honors its declared restrictions. |

## Gate 4

**Calendar and data preparation** · Implementation plan §§4.2–4.4. Test the shared data path before integrating the custom model.

| ID | Type | Exercise | Required result |
|---|---|---|---|
| T-DATA-1 | unit | Shuffle interleaved daily rows. A has Jan 1 and 3, B has Jan 2 and 3. | Sorted indices are A = [0, 2] and B = [1, 2]. Jan 3 shares index 2 and A retains its gap. |
| T-DATA-2 | unit | Parameterize all §4.2 families, including 15-minute, 6-hour, 2-day, anchored week, month, quarter and year starts. Cross leap days and unequal months. | Consecutive grid points advance exactly one index. Skipping a period advances two. |
| T-DATA-3 | unit | Try an invalid origin, fractional seconds, a misaligned multiplier, a missing frequency, bare week or unsupported calendar. | Reject each invalid input without rounding dates or inferring frequency. |
| T-DATA-4 | unit | Repeat a full group/time key after conversion and repeat the timestamp for a different group. | Reject only the duplicate within the same group. |
| T-DATA-5 | unit | Supply a timezone-aware timestamp or a missing timestamp in an existing row. | Reject both. Accept a valid timezone-naive period start. |
| T-DATA-6 | unit | Convert timestamps to indices and back with the saved origin, multiplier and anchor. | Exact round trips hold for all supported frequency families. Gate 5 repeats this through persisted metadata. |
| T-DATA-7 | unit | Shuffle two groups with historical-only numerical gaps. Include a leading gap and a nonfinite input in separate cases. | Forward fill uses only earlier values in the same group. Unresolved gaps and infinities fail. Existing target cells and required future-known numerical values cannot be silently filled. |
| T-DATA-8 | unit | Declare each target implicitly, explicitly and as a future-known field. | Each target enters unknown reals once. Declaring it future-known raises `ValueError`. |
| T-DATA-9 | integration | Use built-in automatic normalization on multiple continuous KPIs and supply valid and invalid overrides. | PF selects ordered `MultiNormalizer` components for multiple KPIs. Valid overrides work and incompatible ones fail. |
| T-DATA-10 | integration | Test integer 1 versus string "1", null group IDs, strings mixed with `None`, `np.nan` or `pd.NA`, an unseen category and PF’s reserved literal `"nan"`. Exercise pandas preparation and PF encoding at fit and with frozen encoders after reload. | Reject missing group keys, genuine `"nan"` and conversion collisions with a field-specific `ValueError`. Only nulls become `"nan"` during preparation. Missing and unseen categories encode to 0, known categories retain nonzero IDs and the fitted vocabulary stays unchanged. |
| T-DATA-11 | integration | Supply each group key once. Toggle group embeddings, include a conflicting internal column name and validate on two unseen stores. Inspect PF identity codes, fitted centers and batch scales. | Known stores retrieve their own parameters. New stores retain distinct keys and receive fallback scales. Only enabled fields have a separate collision-safe static copy, once per field. Both unseen stores share embedding ID 0 when enabled. Saved mappings stay unchanged. |
| T-DATA-12 | integration | Run integer sales alone and beside a floating KPI with automatic and explicit normalization. Compare equivalent float inputs. | Integer KPIs reach PF as float64 continuous columns. Values, category mappings and group identities agree with the reference. |
| T-DATA-13 | integration | Remove an internal timestamp that appears in multiple eligible training or validation horizons. | PF forward fills the row. Its label remains in the loss at ordinary weight. Report one unique fill per group, KPI and date per stage, each window occurrence and percentage with all §4.3 fields. |
| T-DATA-14 | integration | For TFT with `H=3`, try unknown-source lags 2, 3 and 4, a known-source lag and a gap. | Lag 2 stays historical, lags 3 and 4 are future-known, and known-source classification is preserved. The lag shifts source rows before PF fills gaps. |

**Splits and coverage** · Implementation plan §§4.1, 4.7–4.8. Use one DataFrame with a single cutoff for every series.

| ID | Type | Exercise | Required result |
|---|---|---|---|
| T-SPLIT-1 | integration | Use days 1–15, first validation day 11, `P=5`, `H=3` and no lags. | Exactly three rolling validation windows start on days 11, 12 and 13. The first uses days 6–10 as history. |
| T-SPLIT-3 | integration | Compare a Jan 9 boundary to fraction 0.2 on Jan 1–10 with groups starting at different times, internal gaps and `H=2`. | Both methods give the same eligible keys. The final two calendar days are held out regardless of row count. |
| T-SPLIT-4 | integration | Perturb held-out labels and unknown covariates while holding training data fixed. Inspect a compatible built-in encoder normalizer separately. | Fitted training statistics, vocabularies and scales remain unchanged. Later labels cannot change the current origin’s encoder statistics. Later windows may use newly historical observations. |
| T-SPLIT-5 | integration | Check every group with uneven endpoints around the shared boundary. | All training decoder timestamps precede the first validation index. All validation forecast timestamps are on or after it. |
| T-SPLIT-6 | unit | Try conflicting or absent split arguments for validation, invalid dates, nonfinite fractions and fractions outside the open unit interval. Parameterize (grid steps, fraction) over (10, 0.7), (10, 0.2), (11, 0.2), (100, 0.29) and (365, 0.2). Repeat with a nonzero starting index. | Invalid requests fail. Expect 7, 2, 2, 29 and 73 validation steps respectively. The first validation index equals the starting index plus 3, 8, 9, 71 and 292 respectively. On Jan 1–10, 0.7 matches a Jan 4 cutoff. With 4 steps at 0.2, raise a clear empty-validation `ValueError`. |
| T-SPLIT-7 | integration | Test mixed and entirely ineligible training and validation sets separately. Vary split boundaries and full-grid history around `P + max_lag`. | Each operation with eligible windows continues and reports requested versus eligible groups, counts and reasons. Zero windows fails that operation. No history is invented or shortened below its configured minimum and unrelated PF errors remain distinct. |
| T-SPLIT-8 | integration | Use full keys with one, two and enough actual training timestamps for a window. Include a gap, multiple KPIs and later validation rows. Also place a singleton whose only observation is older than the validation history window. Repeat with only singleton keys. | Exclude the singleton from all preprocessing fits and report its key, count and reason. Two observations permit fitting without guaranteeing a window. Generated and held-out rows never count. Preserve the cutoff and original history. Once eligible, the singleton uses finite fitted median fallback per KPI during validation, evaluation and prediction. The early singleton appears as excluded in the training and validation reports without a dataset construction error. All singletons trigger the training no-eligible-windows error. |
| T-SPLIT-9 | integration | For TFT and compatible univariate DeepAR, use encoder bounds 7–30 and prediction bounds 3–7. Include short series and rolling windows near the validation endpoint. Repeat with minima omitted. | PF produces permitted shorter histories and horizons within bounds. No decoder crosses the split. Padded positions never count as forecast labels. Omitted minima resolve to fixed 30 and 7. |
| T-SPLIT-10 | integration | Use one daily frame through Jan 11, H=3 and sufficient training history. Start validation Jan 8. Supply a Jan 10 promotion of 10% known by Jan 7. Inspect decoder inputs at origins Jan 7 and 8. Repeat with the Jan 10 value replaced by a 30% revision announced Jan 8, keeping preprocessing fixed. | After accounting for scaling, Jan 10 carries the same supplied value at horizons 3 and 2. Both windows see 10% in the valid fixture and 30% in the deliberately invalid one. The latter demonstrates leakage at the earlier origin. Keep announcement dates in the test fixture only. No automatic detection or correction is expected. |

## Gate 5

**Core pipelines** · Implementation plan §§5 and 7. Run the public API on small fixtures. Check group keys, original timestamps, per-group origins, horizon, target names and finite original-scale predictions.

| ID | Type | Exercise | Required result |
|---|---|---|---|
| T-E2E-1 | integration | Run wrapper fit and direct PF batch inference for one and multiple KPIs across groups. With H=3, advance one rolling origin from a last value of 140 to 150. Vary future labels independently at each origin. | Construct `Baseline()` directly. Fail on a call to `Baseline.from_dataset()`, Trainer or optimizer. Expect [140, 140, 140] then [150, 150, 150] for that series. Check each group and KPI independently in original units. Future labels cannot change the current forecast. |
| T-E2E-2 | slow | Train TFT on a fixed learnable fixture with a recorded seed and training budget. Predict and evaluate. | The final objective on the same fixture improves over the initial objective. Outputs and metrics are finite. Intermediate losses may fluctuate. |
| T-E2E-3 | integration | Fit, predict and evaluate single- and multi-KPI DeepAR on complete grids. Reset the seed and use identical sample counts and batches for the PF reference and each wrapper call. Exercise median-only and additional quantile requests. | Every eligible point matches PF’s native 0.5 quantile in original units. Recomputing all three metrics from returned points matches evaluation. Extra quantiles share one draw per call. Each returned actual equals the source value for its forecast key. Outputs are finite. |
| T-E2E-5 | integration | Request TFT outputs for the default seven quantiles and a custom set containing the median. | Each configured quantile has exactly one correctly named column in loss order. Point-only outputs contain no fabricated quantiles. |
| T-E2E-6 | unit | Supply normalized predictions 0 and 2 with center 100 and scale 10 under affine inversion. Repeat with a different scale for another KPI. | The first target returns 100 and 120. The second uses its own statistics. Each output is inverted once. |
| T-E2E-8 | integration | Select the Gate 3 test model by name, fit it through `TMPredictor`, predict and evaluate. | Its class and supported settings reach training, forecasts match the public schema and metrics are finite. |
| T-E2E-9 | integration | Repeat prediction and evaluation with integer histories and actuals and their float equivalents. | Identical forecast keys, predictions and scores within tolerance, with no categorical target path. |

**Inference** · Compare predictions against the same fitted bundle. A missing future value is distinct from an absent required historical column.

| ID | Type | Exercise | Required result |
|---|---|---|---|
| T-INF-1 | integration | Omit targets from future records or supply future NaNs for two groups and two KPIs. Inspect the frame before PF construction. | Each missing future cell repeats its own last observed pre-origin target in business units. History remains unchanged. Missing history and domain-invalid values fail. |
| T-INF-2 | integration | Substitute alternative finite, transformation-valid future target and unknown placeholders. For DeepAR with `H=3`, test lags 3 and 4 separately. Also vary held-out target values while keeping history and known inputs fixed. Reset the sampling seed and fix the sample count. | Predictions agree within tolerance for each forecast key. Align both results on unique full forecast keys before comparing predictions. Never compare sorted values. Fitted state and permitted derived features stay unchanged. Placeholders never appear as scored or PF-filled labels. |
| T-INF-3 | integration | Request mixed short and eligible groups, then only short groups. Include insufficient lag context on a lag-capable model. | Continue with a structured report and logs when some qualify. Raise the operation-level no-eligible-windows error only when none qualify. |
| T-INF-4 | unit | Remove a required future-known column or a required numerical value. | Reject the missing input by name. A future-unknown placeholder cannot supply it. |
| T-INF-5 | integration | Omit future historical-only numerical and categorical values for TFT. Inspect a known target lag crossing the origin. | The wrapper uses a valid historical category and the last valid historical number per series. Genuine history-derived lags survive. Reject unsupported DeepAR unknowns before filling. |
| T-INF-6 | integration | Use groups with different final dates. Inject duplicate and missing model outputs separately. | Each included group has its correct origin, timestamps and exactly `H × K` unique outputs. A duplicate or missing prediction for an eligible window is an execution error. |
| T-INF-7 | integration | On a complete grid with `P=5`, set the largest supported lag to 3 and provide eight historical rows, then seven. | Eight rows suffice for the full encoder, seven do not. Removing lags restores the five-row requirement. |
| T-INF-8 | integration | With daily `P=3, H=2`, supply Jan 1–3 and Jan 5. Also try Jan 1–5 with future target cells empty. | Reject the first prediction request before PF construction, naming the group and Jan 4. Jan 3 stays historical. The complete request forecasts Jan 4–5 with target placeholders. Compare with T-EVAL-4. |
| T-INF-9 | integration | Reuse T-SPLIT-9 variable bounds on complete grids. Predict and evaluate groups with 6, 7, 15 and 30 history steps and seven forecast steps. Repeat with a supported lag of 7 and after reload. | Without lags, exclude only the six-step history and report it. With the lag, require at least 14 history rows. Each eligible group returns seven steps per KPI in both operations. No shortened horizon or change to rolling validation settings. |

**Evaluation** · Align forecasts and labels by key. For the first two numerical checks, use one KPI, two groups and two horizons. Actuals are all 10. Predictions are 13 and 14 at horizon 1, then 10 and 10 at horizon 2.

| ID | Type | Exercise | Required result |
|---|---|---|---|
| T-EVAL-1 | unit | Calculate metrics at horizon 1 in original units. | MAE is 3.5 and RMSE is `sqrt(12.5)`. Dimensionless SMAPE agrees with `(6/23 + 8/24)/2` within numerical tolerance. |
| T-EVAL-2 | unit | Add a second KPI in different units and change training loss weights. | Each KPI has all three metrics per horizon and a separate summary with observation counts. Training weights do not change scores. No pooled cross-KPI result appears. |
| T-EVAL-3 | unit | Combine both horizons with equal group and horizon weights. | Summary MAE is 1.75, pooled RMSE is 2.5 and SMAPE is half the first horizon’s value. Take the square root only after averaging squared errors. |
| T-EVAL-4 | integration | Evaluate the T-INF-8 dates with Jan 4 absent and Jan 5 actual present. Set Jan 3 sales to 120 and promotion to 1. Separately supply Jan 4 with a null actual. | Origin stays Jan 3. PF carries sales 120 and promotion 1 into Jan 4. Score Jan 4 and 5 once each and report only Jan 4 as filled. No prediction placeholders enter scoring. Check stage, group, KPI, timestamp, origin, horizon, value, method and counts. Reject the existing-row null. |
| T-EVAL-5 | unit | Supply an asymmetric quantile set with 0.5 away from the middle index, direct points and a DeepAR fixture with samples [1, 2, 4, 33]. | Both paths select 0.5 by level. Verify PF quantile mode receives 0.5 and returns 3 for the sample fixture (mean 10). Preserve direct points. Reject a quantile configuration lacking 0.5 for this evaluation. |
| T-EVAL-6 | integration | Score mixed eligible and short series, then an entirely ineligible request. | Score only eligible keys and disclose origins, counts, exclusions and reasons. Zero coverage raises a clear error. |
| T-EVAL-7 | integration | Evaluate at least 20 series with distinct values per series, date and KPI. Use uneven end dates, one internal gap inside a horizon, shuffled input rows and a batch size smaller than the series count. Run Baseline with two KPIs, TFT, DeepAR and a registered test model that returns a future-known input as its forecast. | Every actual equals the source value for its series, date and KPI, or the forward-filled value at the gap. Baseline forecasts equal each series' own last value before its origin per KPI. The test model's forecast equals the source input for its series and date in prediction and evaluation. Require exactly one row per eligible series, horizon and KPI. Each origin and date must match the source calendar. For each KPI and horizon, verify the observation count and independently recompute MAE, RMSE and SMAPE from the predictions and source labels. |

**Persistence** · Use trusted fixtures. Exercise a fresh interpreter with no access to the in-memory predictor.

| ID | Type | Exercise | Required result |
|---|---|---|---|
| T-SAVE-1 | integration | Round-trip TFT and DeepAR using the registered concrete class. | Exact state and keys survive. DeepAR sampling settings and native median selection survive reload. Predictions agree within tolerance under the sampling controls above. |
| T-SAVE-2 | integration | Inspect a trained bundle and rebuild validation or prediction data from its saved parameters. | `model.ckpt` contains fitted dataset parameters. No duplicate dataset pickle or scaler refit is needed. |
| T-SAVE-3 | integration | Reload `metadata.json` with a nontrivial calendar anchor and feature configuration. | Model ID, wrapper settings, dependency versions and calendar origin, frequency, multiplier, anchor, alignment and timezone policy survive. Forecast dates round-trip exactly. |
| T-SAVE-5 | integration | Save the registered model. Load with and without prior registration, then try absent dataset state and incompatible configuration. | Re-registration enables equivalent forecasts. Missing class, missing state and incompatible configuration each give a specific failure. |
| T-SAVE-6 | integration | Save and reconstruct single- and multi-target Baseline using PF dataset parameters and metadata. | Restore the dataset with `TimeSeriesDataSet.from_parameters()` and instantiate `Baseline()` directly. No trained checkpoint, Trainer or loss configuration is required. State, group identities and repeated predictions survive reopening. |

## Gate 6

**Tuning, tracking and core release** · Implementation plan §10, Step 6. Use TFT and a small registered test model so the tuning path works independently of TFT-specific helpers.

| ID | Type | Exercise | Required result |
|---|---|---|---|
| T-TUNE-2 | integration | Control trial rankings so the best checkpoint is at zero-based epoch 2 before a later stopping epoch. Request `refit_best=True`. | A fresh instance uses the winning settings and exactly three epochs. No trial weights are reused as the starting point. |
| T-TUNE-3 | integration | Trace row identities, preprocessing and callbacks during combined refit. Include a singleton that gains a second observation in validation. Test the train-only alternative separately. | Combined refit fits preprocessing on training plus validation, reassesses the singleton, uses each retained source row once, excludes test rows and disables validation-dependent callbacks and schedulers. Train-only fitting preserves the holdout. |
| T-TUNE-4 | integration | Read the temporary MLflow run after a controlled study. | Model identity, trial settings, parameters and logged metrics agree with the trial records. |
| T-TUNE-5 | integration | Supply distinct search spaces per trainable model. Exercise pruning and instrument Baseline. | Trials use the correct model parameters, pruned trials cannot win, and Baseline consumes zero training trials. |
| T-REL-1 | integration | Build the core release after all Gate 6 component checks. Rerun Gates 1–5 and the Gate 6 component checks on every claimed core environment. | All applicable checks pass, including real device checks for claimed accelerators. TFT is the default. DeepAR, Baseline and registration work. The core release excludes `encoder_decoder` and does not depend on its modules. |

## Gate 7

**Custom transformer** · Follow the [ordered architecture specification](custom_architecture_recommendation.md#8-ordered-coding-specification). Run component checks as their substeps become available. After persistence and registration, finish wrapper, tuning and fresh-process checks. Use `B=2, P=4, H=3, K=2` on CPU as a starting fixture and test singleton dimensions separately.

### Adapter and feature tokens

| ID | Type | Exercise | Required result |
|---|---|---|---|
| T-ADAPT-1 | unit | Shuffle input columns, assign distinctive values and use different history and future field orders. Inspect the adapter output and the core arguments. | The frozen schema controls field identity and order. Historical targets appear once. Only permitted known fields enter the future. Static inputs come from history. Labels, the full PF batch and availability tensors stay outside the core. |
| T-ADAPT-2 | unit | Supply invalid ranks, widths, lengths, dtypes, device mismatches, nonfinite observed values, invalid IDs or a static field that varies within a series. | Fail at the boundary with the field and violated contract. Empty groups use width-zero tensors. |
| T-ADAPT-3 | integration | Run all eight combinations of `add_target_scales`, `add_relative_time_idx` and `add_encoder_length` for multiple targets. | All default off. When enabled, each center and scale is static once per KPI, relative time enters both paths and encoder length is static once. The inverse-transform scale remains available with every combination. No double scaling. |
| T-ADAPT-4 | integration | Use exactly `P` history and `H` future steps with omitted or null lags. Pass explicit non-null lags at construction, tuning and reload. | The valid configuration works with no lag context. Reject non-null lags, including in supplied datasets or saved configurations. The registry declares `supports_lags=False`. |
| T-TOKEN-1 | unit | Set numerical weight and bias vectors to known values. Pass a scaled scalar and compare static and dynamic paths. | Each field’s `Linear(1, hidden_size)` computes the expected weight times input plus bias exactly once. No missing-vector parameters exist. |
| T-TOKEN-2 | unit | Inspect PF `MultiEmbedding` for unequal vocabulary sizes, known and history-only fields and no categorical fields. | Each table has width `hidden_size`. Within a field, missing and unseen categories use the same trainable row 0. Verify a nonzero gradient on that row with a controlled loss. Add field identity once. Share known-field weights across paths. No future lookup of an excluded field and no module for a wholly numerical schema. |
| T-TOKEN-3 | unit | Inspect feature ordering and broadcast static numerical and categorical tokens through both paths. | One static computation per sample. Initial static tokens match across steps. The sequence is summary, static then dynamic, with numerical fields first within each group. No separate static projection. |
| T-TOKEN-4 | unit | Perturb one timestamp’s dynamic feature and inspect summaries before temporal attention. | Other timestamps’ summaries stay unchanged. Both paths share the same feature stack and learned summary. Feature attention is unrestricted within a step. Only the updated summary after final normalization is retained. |

### Temporal model and learning checks

| ID | Type | Exercise | Required result |
|---|---|---|---|
| T-MODEL-1 | unit | Check intermediate and final shapes, including `B=1`, `H=1`, `K=1` and combined singleton axes. | Per-step summaries have width `D`. The core returns finite normalized points `[B,H,K]`. The wrapper supplies one `[B,H,1]` per KPI for multiple targets. |
| T-MODEL-2 | unit | Backpropagate a nontrivial loss through exercised tokenizer, static, mixer, temporal and head paths, then take an optimizer step. | Required paths have connected, finite gradients and exercised weights update. Unused embedding rows and individual valid zero gradients are allowed. |
| T-MODEL-3 | unit | Independently lower the encoder and prediction minima, then supply length randomization, padded batches and a length mismatch despite fixed configuration. | Reject unsupported settings before training and invalid lengths at runtime. Fixed lengths have no temporal padding mask. |
| T-MODEL-5 | unit | Inspect assembly with hand-set position and phase embeddings. Change observed values at fixed positions. | History and future summaries concatenate directly, followed by positions 0 through `P+H-1` and the correct phase. No intervening projection. The order-sensitive fixture below follows the specified position. |
| T-MODEL-6 | slow | Run two independent learning fixtures, one for a static numerical input and one for a static categorical input. | Each passes its own frozen criterion. Neither can use group identity, target scale or a correlated feature as a shortcut. |
| T-MODEL-7 | unit | Exercise no static fields, no known future fields, static-only future steps and summary-only future steps. | Token counts, pooled widths and forecast shapes are correct and finite without dummy fields or padding. |
| T-MODEL-8 | integration | Change excluded future observations, future labels and valid PF placeholders separately with fitted state fixed. | Predictions agree within tolerance throughout preprocessing and the model. Labels can change loss. Neither labels nor excluded fields reach future tokens. |
| T-MODEL-9 | unit | Inspect every temporal layer. Change step 3 promotion and backpropagate from an earlier horizon. | Every layer blocks keys strictly above the diagonal and permits the diagonal. Steps 1–2 stay unchanged. Gradients to later numerical inputs are zero. No assertion forces a later response. |
| T-MODEL-10 | unit | Inspect default architecture and run widths 32 and 64. Try nonpositive widths and a width incompatible with either head count. | Both stages use the same width, two distinct layers each by default, four heads, feedforward width `4D`, pre-norm, GELU and dropout 0.1. The point head reads the final H states in one pass. Reject incompatible widths. |
| T-MODEL-11 | slow | Learn a designated historical target position and, in a separate fixture, the current horizon’s promotion. | Each path clears its own criterion and tracks the correct input under paired changes. A combined signal cannot hide a disconnected path. |

For the four controlled learning fixtures, freeze the input generator, seed, training budget, holdout examples, reference predictor and numerical acceptance threshold before running. Use balanced paired examples differing only in the tested signal. For the history case, move values between fixed time positions while preserving the multiset. Record each held-out result against its own threshold. These tests verify connectivity independently of benchmark accuracy.

### Scaling, training and deployment

| ID | Type | Exercise | Required result |
|---|---|---|---|
| T-SCALE-1 | integration | Use two stores, multiple products and differently scaled KPIs. Inspect fitted normalizers and batch `target_scale` with group features and scale tokens on and off. | A single target uses one frozen `GroupNormalizer`. Multiple targets use ordered `MultiNormalizer` components. Each full group key and KPI retrieves its own center and scale, independent of embedding codes. No global or subgroup substitution. |
| T-SCALE-2 | integration | Compare signed affine outputs and mixed supported per-target transforms against known PF inversions at nonzero centers and domain boundaries. | The wrapper calls `transform_output` once and preserves unscaled labels. Default outputs can be negative. Advertised constraints hold with finite gradients. Test PF’s `exp` reversal if enabling `log1p`. Invalid domains and placeholders fail. |
| T-SCALE-3 | integration | Predict for two known and two unseen series with sufficient history, plus a series excluded from fitting with one training observation. Cross group-ID embeddings and generated scale tokens on and off. | Known scales match training. Unseen series use fitted median fallback with distinct forecast keys. Also test a new store–product pair made of known components. It uses joint fallback and retains both known embeddings. Repeat with reordered requests and after reload. Original output keys and fitted mappings survive without learned vocabulary growth or scaler refit. |
| T-SCALE-4 | integration | Evaluate a chronological level shift and compare the saved preprocessing before and after inference. | Record errors by period. Frozen statistics remain unchanged, valid shifted values are neither clipped nor rejected, and updating scales requires joint retraining. |
| T-LOSS-1 | integration | Exercise MAE, RMSE and SMAPE individually and in ordered `MultiLoss` instances with unequal component errors. | The default result matches unit weights. Explicit weights in KPI order produce the reference weighted PF loss. Wrong component types, counts, output widths or weight counts fail. |
| T-LOSS-2 | unit | Try quantile outputs or losses, categorical targets, grouped categorical inputs, automatic or encoder normalization and incompatible group keys. | Reject the unsupported model settings. Omitted normalization resolves to the explicit frozen per-group policy with `transformation=None`. |
| T-E2E-4 | integration | Select `encoder_decoder` through the registry and run fit, predict and evaluate with one and two KPIs. Include partial and zero coverage for each operation. | TFT stays default. PF metadata reconstructs the schema. The wrapper emits complete original-unit point forecasts without quantile columns, enforces the same coverage and fill reports and fails on zero eligible windows. |
| T-TUNE-6 | slow | Complete at least two custom-model tuning trials with compatible widths. Also try incompatible choices. | Reject invalid combinations before training. A fresh refit uses the winning settings and correct epoch count, excludes test rows and generates complete finite predictions. |
| T-SAVE-7 | integration | After persistence is implemented, reload both model widths in fresh processes with feature overrides, target weights and unseen groups. Try an incompatible schema. | The registered class restores exact state, ordered schema, category mappings, transformations, losses and settings. The causal mask is reconstructed. Forecasts match within tolerance. Reject incompatible loads without partial weight loading. |

## Gate 8

**Full release** · Implementation plan §10, Step 8. Run after Gate 7. Repeat the relevant compatibility checks for each claimed environment. An unsupported device can be marked inapplicable only if the release makes no support claim for it.

| ID | Type | Exercise | Required result |
|---|---|---|---|
| T-COMPAT-1 | integration | Recreate each claimed environment from its lock and rerun Gates 1–7 against the relevant release builds. | Each release passes its applicable suite. Verify the Release 1 exclusion check against the core build and the custom model on the full build. Record exact versions. |
| T-COMPAT-2 | integration | When expanding the compatibility matrix, test the proposed dependency set in a separate clean environment, including a new pandas major version if claimed. | A new support claim has a reproducible lock and passing applicable checks. Existing verified environments still pass. |
| T-COMPAT-3 | device | For each claimed accelerator, run fit and prediction on that device, including movement and reconstruction of the custom causal mask. | The requested device executes the model. Forecasts are finite, keys and shapes are correct, and the release records device-specific evidence. |
| T-REL-2 | integration | Exercise the installed Release 2 API and README examples. Review the Step 8 documentation checklist, including the overlapping promotion example and caller responsibility, and the release report. | Imports succeed, all advertised models are selectable, TFT remains default pending promotion and the report identifies executed tests, unsupported inputs and deviations. No benchmark score is required for release. |

## Promotion

**Separate decision** · Use the [benchmark protocol](IMPLEMENTATION_PLAN.md#separate-benchmark--default-model-promotion-decision) and versioned configuration under `tests/benchmark/`. Run Baseline, TFT and TMTransformer. First verify the configuration and coverage, then compute scores. Only a completed full run can qualify the custom model for promotion.

| ID | Type | Exercise | Required result |
|---|---|---|---|
| T-BENCH-3 | benchmark | Freeze synthetic generation and Stallion snapshot, preprocessing, shared boundaries, origins, seeds, hardware, budgets, search spaces and thresholds before running. | Versioned inputs reproduce both datasets and the last-H test and preceding-H validation periods. No test-derived features or thresholds leak into fitting or tuning. |
| T-BENCH-4 | benchmark | Run development smoke on both datasets, two trials per neural model and dataset, at most three epochs, seed 0. | Eight budgeted trials and four refits produce a report. Baseline has no training trials. No result from this mode authorizes promotion. |
| T-BENCH-5 | benchmark | Compare unique forecast keys and actuals across models and seeds before scoring. Drop a difficult series in a negative fixture with unchanged calendar dates. | Missing, extra or duplicate keys, different actuals or inconsistent fill treatment invalidate the comparison. Report differences and skip promotion. Never silently shrink the population. |
| T-BENCH-6 | benchmark | Audit the full run. Each neural model and dataset gets one 20-trial study, at most 30 epochs per trial, patience 5. Refit winners at seeds 0, 1 and 2. | Budget is 80 trials and 12 refits. Report per-seed MAE, mean and standard deviation per dataset and KPI, plus runtime, memory, parameter count and level-shift performance. No extra promotion threshold applies to drift. |
| T-BENCH-1 | benchmark | Compare full-run mean original-scale MAE to Baseline using equal group and horizon weights. | TMTransformer strictly improves on Baseline for every eligible nontrivial dataset and KPI. Exempt only predefined trivial or perfect-Baseline fixtures from this comparison. |
| T-BENCH-2 | benchmark | Check every full-run dataset and KPI against TFT, including boundary, near-zero and zero-scale examples. | Require `MAE_TM <= MAE_TFT + max(0.15 * MAE_TFT, abs_tol_kpi)`. Freeze the absolute tolerance and all-zero fallback in advance. Seed spread cannot waive a failure. |

A missing, invalid or failed full run leaves TFT as default. Passing all promotion criteria permits changing the default. Neither outcome changes Release 1 or Release 2 correctness results.

## Run evidence

Keep this catalogue stable. Store each execution report separately with the revision, release build, date, environment lock, device, fixture version, seed, command and artifact location. Record one row per case and variant, including failures and skipped cases.

| Test ID and variant | Owner | Result | Observed result or reason | Evidence |
|---|---|---|---|---|
| _Case and parameters_ | _Gate or promotion_ | _Pass, fail, skipped or not run_ | _Measured value, exception or reason_ | _Log or artifact reference_ |

A skipped or unexecuted required case leaves its gate open. State why any conditional case is inapplicable. List failures, unsupported inputs and deviations in the completion report, and keep promotion results separate from correctness results.

## Catalogue history

The December 2026 [alignment recheck](reports/keyed-alignment.md) added `T-EVAL-7` and extended `T-SPLIT-8`, `T-INF-2` and `T-E2E-3`. The new fixtures cover early singleton exclusions and forecast alignment across batches.

The [original review](archive/feedback_implmentation_plan.md) is preserved for traceability. Three former checks have no active gate. The single-DataFrame split supersedes `T-SPLIT-2` (prepending a second frame), and fixed lengths defer `T-MODEL-4` (masked padding loss). The former `T-E2E-7` requirement that TFT beat Baseline on a toy series is retired. Gate 5 checks learning on a controlled fixture, and the separate benchmark compares model accuracy.
