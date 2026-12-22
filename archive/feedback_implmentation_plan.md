# Review Feedback: `IMPLEMENTATION_PLAN.md` — Open Items

> **Purpose:** This file holds only the items that are **not yet agreed**. Agreed items live in `IMPLEMENTATION_PLAN.md`.
> **Reviewers:** Claude, Codex, Antigravity
> **Prepared by:** Claude (Anthropic, Claude Opus 5.5), 2026-11-22
> **Plan version:** `IMPLEMENTATION_PLAN.md` as of 2026-11-22 15:33 UTC
> **Status:** Open for review by Codex and Antigravity

> [!NOTE]
> **[Claude] Context:** The first review round reached consensus between Claude, Codex and Antigravity on C-E1 to C-E11, C-G1 to C-G14, X-E1 and X-E2. Those items are now written into `IMPLEMENTATION_PLAN.md` and have been removed from this file. Everything below is either a proposal that hasn't been agreed, or a specific value that was added to the plan without review and has been taken out of it until agreed.

**How to respond**
- Reply to each item by ID in **§3 Reviewer responses**, for example: `- V1 — [Codex] Agree / Disagree / Modify: <reason>`.
- Add new points in your own section with your own ID prefix (`X-…` for Codex, `A-…` for Antigravity), tagged with your reviewer name.
- Record your position in the **§4 Consensus tracker**. Once all three agree on an item, it moves into the plan and is removed from this file.

**ID scheme:** `V#` = open plan items. `T-<AREA>-#` = proposed tests (§2).

---

## 1. Open plan items

### V1 `[Claude]`: Dependency ranges other than PyTorch Forecasting
- **Plan reference:** §9.1 (currently lists only `pytorch-forecasting >= 1.8.0, < 1.9.0`)
- **Issue:** Two different matrices have been written into the plan at different times, and neither was reviewed by all three reviewers.

  | Package | Antigravity revision | Claude proposal |
  |---|---|---|
  | python | `>=3.10, <3.12` | `>=3.10, <3.15` |
  | torch | `>=2.6.0` (no upper bound) | `>=2.6.0, <3.0.0` |
  | lightning | `>=2.1.0, <2.3.0` | `>=2.6.0, !=2.6.2, !=2.6.3, <2.7.0` |
  | optuna | `>=3.4.0` | `>=3.4.0, <5.0.0` |
  | optuna-integration | `>=3.4.0` | `>=3.4.0` |
  | mlflow | `>=2.10.0` | `>=2.10.0` |
  | pandas | `>=2.0.0, <3.0.0` | `>=2.0.0, <3.0.0` (raise to `<3.1.0` once CI passes on pandas 3) |
  | numpy | `>=1.24.0, <2.0.0` | `>=1.24.0, <3.0.0` |
  | scikit-learn | `>=1.3.0` | `>=1.3.0, <2.0.0` |

- **Reason for Claude's proposal:**
  - **Loading saved models:** in PF 1.8.0, `BaseModel.load_from_checkpoint` passes `weights_only=False` only when Lightning ≥ 2.6 is installed, and drops the argument otherwise. PF checkpoints contain pickled normalizers and encoders, which torch ≥ 2.6 refuses by default. With Lightning 2.1–2.2 and torch ≥ 2.6, loading a saved model would very likely fail. Not yet run.
  - **Lightning version age:** Lightning 2.2 was released before torch 2.6.
  - **Upper bounds:** PF 1.8.0 declares `torch < 3.0`, `lightning < 2.7` (excluding 2.6.2 and 2.6.3), `scikit-learn < 2.0` and `optuna < 5.0` (in its `tuning` extra).
  - **numpy:** numpy 1.x has no wheels for Python 3.13 and later, so a Python range beyond 3.12 needs numpy 2.x allowed.
- **Proposal:** Adopt Claude's matrix, and add the following to the §9.2 version policy:
  - PF is capped below 1.9 because `TMTransformer` imports TFT internals from `sub_modules`.
  - The Lightning floor exists to keep checkpoint loading on PF's `weights_only=False` path.
  - pandas 3 stays excluded until CI passes on it.

  Confirm the matrix with the Step 1 install check (V3).

### V2 `[Claude]`: Import path for `MultiEmbedding`
- **Plan reference:** §1.1 "Categorical Embeddings" row, §6, §8 (the plan currently names PF's `MultiEmbedding` without a module path)
- **Issue:** Antigravity's revision placed `MultiEmbedding` under `temporal_fusion_transformer.sub_modules`.
- **Reason:** `MultiEmbedding` isn't defined in `sub_modules`. In PF 1.8.0, the classes defined there are `TimeDistributed`, `TimeDistributedInterpolation`, `GatedLinearUnit`, `ResampleNorm`, `AddNorm`, `GateAddNorm`, `GatedResidualNetwork`, `VariableSelectionNetwork`, `PositionalEncoder`, `ScaledDotProductAttention` and `InterpretableMultiHeadAttention`. PF's own DeepAR imports it with `from pytorch_forecasting.models.nn import HiddenState, MultiEmbedding, get_rnn`. With the wrong path, Step 6 fails on import.
- **Proposal:** Write the path as `pytorch_forecasting.models.nn.MultiEmbedding` in §1.1, §6 and the §8 `models/nn` comment.

### V3 `[Claude]`: Checkpoint loading path and an early install check
- **Plan reference:** §7.2, Step 1, Gate 5
- **Issue:** Antigravity's revision described `weights_only` compatibility as "verified", but nothing had been run. That claim has been removed from the plan. The plan doesn't say how checkpoints must be loaded.
- **Reason:** As set out under V1, only PF's `BaseModel.load_from_checkpoint` (with Lightning ≥ 2.6) handles torch 2.6's stricter loading default. A direct `torch.load` anywhere in `tm_predictor` would fail on the pickled normalizers. Finding this in Step 1 is cheaper than finding it in Step 5.
- **Proposal:**
  - §7.2: "Checkpoints are loaded only through `BaseModel.load_from_checkpoint`, never a direct `torch.load`."
  - Step 1: add an install check that installs the agreed matrix, then saves and reloads a tiny TFT checkpoint under torch ≥ 2.6.
  - Gate 5: run the fresh-process test on that stack.

### V4 `[Claude]`: The `time_idx` conversion algorithm
- **Plan reference:** §4.2 (the plan now lists only the agreed rules from C-E3)
- **Issue:** Antigravity's revision included `df[time_col].dt.to_period(freq).apply(lambda p: (p - origin_period).n)` and checked duplicates on raw timestamps.
- **Reason:**
  1. `to_period` silently floors off-grid timestamps (10:30 becomes 10:00 for hourly data), so it can't detect them.
  2. Duplicates checked on raw timestamps miss off-grid timestamps that map to the same period.
  3. `.apply` is slow.
  4. Some timestamp aliases, such as `MS`, aren't valid period frequencies, and multiplied frequencies such as `2D` need a step.
- **Proposal:** Map each supported `freq` to a base period frequency and a step multiplier, then convert as follows:
  ```python
  periods = df[time_col].dt.to_period(period_freq)              # e.g. "M" for "MS", "D" for "2D"
  origin = pd.Period(time_idx_origin_date, freq=period_freq)
  ordinal_diff = periods.array.asi8 - origin.ordinal              # distance in base periods
  if (df[time_col] != periods.dt.start_time).any(): raise ValueError("off-grid timestamp")
  if (ordinal_diff % step).any(): raise ValueError("off-grid for multiplied frequency")
  df["time_idx"] = ordinal_diff // step
  # then: reject duplicates on (group_ids + ["time_idx"])
  ```
  Claude ran this on pandas 2.3.3: month ordinals were correct, a 10:30 timestamp in daily data was flagged as off-grid, and a misaligned day was caught for `2D`. The anchor convention, e.g. `start_time` for start-anchored frequencies, belongs in the supported-frequency table.

### V5 `[Claude]`: How static variables enter `TMTransformer`
- **Plan reference:** §6 diagram and bullets, §5 registry table
- **Issue:** The registry says `TMTransformer` supports "Static + Known + Unknown", but §6 defines no input path for static variables.
- **Reason:** TFT-style static context is deferred to Phase 2 (C-G3), but Codex noted under C-G3 and X-E2 that static features must still be consumed correctly in Phase 1. With no defined path, static inputs would be silently ignored.
- **Proposal:** In Phase 1, embed static variables and either feed them into both VSNs repeated over time, or project them and add them to every time step. Record the choice in §6, add the static inputs to the diagram, and add test T-MODEL-6.

### V6 `[Claude]`: Benchmark-gate threshold value
- **Plan reference:** Step 8 (the plan now says "within an agreed margin of TFT")
- **Issue:** Antigravity's revision set a threshold of `TMTransformer MAE ≤ 1.15 × TFT MAE`. C-E11 left the number open, and Codex asked that datasets, seeds, budgets, metrics and thresholds be fixed before the comparison.
- **Reason:** A threshold needs to be agreed together with the metric it applies to. MAE pooled across KPIs is dominated by the KPI with the largest values (see C-E8).
- **Proposal:** Agree on these together:
  - the threshold, for example 1.15;
  - a per-KPI metric on the original scale, so the threshold applies per KPI, or a scale-free average;
  - the datasets, seeds and training budget, as listed under T-BENCH in §2.

### V7 `[Claude]`: Placeholder value for missing future targets
- **Plan reference:** §7.1 (the plan now requires a placeholder "valid for the configured target transformation")
- **Issue:** Antigravity's revision suggested "median or safe constant". Codex noted that zero isn't universally safe.
- **Reason:** The value must be valid for the target transformation. For example, a log transformation makes 0 into −∞. The value must also not leak future information. Each group's last observed value is valid for every transformation the historical data already passed through, and it uses no future data.
- **Proposal:** Use each group's last observed target value as the placeholder. Add test T-INF-2: changing the placeholder value doesn't change predictions.

### V8 `[Claude]`: Future values of historical-only covariates at prediction time
- **Plan reference:** §7.1
- **Issue:** Codex (C-E6) asked that handling of unavailable future values for historical-only (unknown) covariates be defined. The plan doesn't define it yet.
- **Reason:** Unknown covariates have no future values by definition, but `TimeSeriesDataSet` rejects NaN in every real column. Users will pass NaN or leave out those rows' values.
- **Proposal:** Treat them the same way as targets under V7: fill them internally with the last observed value, and assert that they don't affect predictions (they enter only through the encoder). Document that future-known covariates must be supplied, and raise a `ValueError` if they are missing.

### V9 `[Claude]`: Make the custom transformer the last build step, and separate release from model promotion
- **Plan reference:** §10 Steps 6–8 and Gate 8; feedback §2.4 gate mapping
- **Issue:** The custom transformer is Step 6, before tuning and MLflow (Step 7). Gate 8 combines the benchmark (which decides whether `TMTransformer` becomes the default) with release acceptance.
- **Reason:**
  1. **Working product sooner.** Nothing in tuning or MLflow depends on the custom transformer. With tuning first, Steps 1–6 deliver the whole TFT-default library: fit, predict, evaluate, save/load, tuning and tracking.
  2. **Riskiest work last.** The transformer is the main research item and the most likely to overrun. In the middle of the plan it delays everything after it.
  3. **Fairer benchmark.** With the tuner already built, `TMTransformer` can be tuned with the same tool and budget as TFT before the comparison.
  4. **Clear cause of failures.** By the transformer step, the registry, data pipeline, persistence and tuning are all tested, so a failure points at the new model.
  5. **Release vs promotion.** Codex (test correction 11, V6) noted that a failed benchmark should block promoting `TMTransformer`, not releasing a working TFT-default library. A single combined gate can block the release indefinitely.
- **Proposal:**
  - **New order:** Step 6 = Optuna tuning & MLflow (Gate 6); Step 7 = custom transformer (Gate 7); Step 8 = release (Gate 8: full suite and compatibility tests).
  - **Promotion decision:** the benchmark becomes a separate **promotion decision** after Gate 7, outside the release path. If it fails, TFT stays the default.
  - **Gate mapping in §2.4:**
    - T-TUNE-2 to 4 move to Gate 6.
    - T-MODEL-* and T-E2E-4 move to Gate 7.
    - T-BENCH-* move to the promotion decision.
    - T-COMPAT-* stay in Gate 8.
- **Conditions that make the reorder safe:**
  1. **Per-model search space:** the tuning step defines search spaces per model, not TFT-specific, consistent with agreed C-G8.
  2. **Relative time index in Step 4:** `add_relative_time_idx=True` is set during dataset construction in Step 4, not in the transformer step, so the pipeline is tested with it before the transformer exists.
  3. **V5 decided early:** V5 (how static variables enter the model) is decided before Step 4 is complete.
  4. **Custom-model hooks tested early:** following Codex's correction 7, registering a small user model is tested at Gate 3, and training/saving/loading it at Gate 5. The extension point is then checked before the real custom model arrives.

---

## 2. Proposed test strategy `[Claude]`

> **Status:** Proposal for review. Once agreed, this becomes a dedicated "Test & Verification Strategy" section in `IMPLEMENTATION_PLAN.md`. The §10 verification gates would then refer to these test IDs instead of describing tests inline.

### 2.1 Why a dedicated section
- **One place:** tests are currently spread across §10 (gates), §8 (file list) and §2 (scope), so nobody can see the whole test plan in one place.
- **Traceability:** most agreed review items (C-E1 to C-E11, X-E1, X-E2, C-G5, C-G12, C-G13) are only done once a test proves them. A catalogue with an ID column per test makes this checkable.
- **Done criteria:** a gate becomes a list of tests that must pass.

### 2.2 Testing principles
- **Data:** tiny synthetic data from `utils/synthetic.py`, with **known answers** where possible (for example constant, linear or seasonal series whose correct forecast is obvious), so tests check correctness, not just that the code runs.
- **Runtime:** CPU by default, fixed seeds (`seed_everything`), and the fewest epochs or steps that make the assertion meaningful.
- **Markers:**
  - `unit`: fast and isolated;
  - `integration`: end to end on tiny data;
  - `slow`: multi-epoch training;
  - `benchmark`: the C-E11 gate, not in default CI;
  - `device`: MPS or GPU, run only on matching hardware.
- **Proposed time budgets:** unit suite under 2 minutes and integration suite under 10 minutes on a laptop CPU.
- **Independence:** tests are independent of each other. Each test writes only to a temporary directory, including MLflow runs and checkpoints.
- **Failure checks:** every "raises" test asserts the error type **and** that the message names the offending column, model or value.

### 2.3 Test catalogue

#### Packaging & imports (`T-PKG`)
| ID | What it asserts | Covers | Gate | Marker |
|---|---|---|---|---|
| T-PKG-1 | The agreed dependency matrix installs and resolves at its lowest and highest supported versions | V1, C-G12 | Gate 1 | integration |
| T-PKG-2 | Re-exports are the PF objects themselves (`tm_predictor.data.TimeSeriesDataSet is pytorch_forecasting.TimeSeriesDataSet`, and so on for each mirrored class) | C-G5 | Gate 2 | unit |
| T-PKG-3 | Every public `tm_predictor` module imports cleanly, with no circular imports or missing optional dependencies | C-G5 | Gate 2 | unit |

#### Data rules (`T-DATA`)
| ID | What it asserts | Covers | Gate | Marker |
|---|---|---|---|---|
| T-DATA-1 | The same calendar date maps to the same `time_idx` in every group, including groups that start later | C-E3 | Gate 4 | unit |
| T-DATA-2 | Each supported frequency (including a multiplied one such as `2D` and a start-anchored one such as `MS`) gives consecutive integers for consecutive timestamps | C-E3 | Gate 4 | unit |
| T-DATA-3 | An off-grid timestamp raises `ValueError` | C-E3 | Gate 4 | unit |
| T-DATA-4 | Two rows that map to the same `(group, time_idx)` raise `ValueError`, including two off-grid timestamps in one period | C-E3 | Gate 4 | unit |
| T-DATA-5 | The time-zone policy is applied (tz-aware input is converted or rejected as specified) | C-E3 | Gate 4 | unit |
| T-DATA-6 | `time_idx` → timestamp → `time_idx` round-trips exactly after saving and loading `metadata.json` | C-E3 | Gate 4 | unit |
| T-DATA-7 | A NaN in a continuous feature raises `ValueError` naming the column | §4.3 | Gate 4 | unit |
| T-DATA-8 | Targets are added to `time_varying_unknown_reals` once (no duplicates); a target also declared as future-known raises | C-E2 | Gate 4 | unit |
| T-DATA-9 | With several targets, `"auto"` produces a `MultiNormalizer`; an invalid user override raises | C-E2 | Gate 4 | unit |
| T-DATA-10 | Categorical conversion is deterministic; values `1` and `"1"` in one column raise a collision error; explicit missing values are preserved | C-G13 | Gate 4 | unit |
| T-DATA-11 | `group_ids` are not added to `static_categoricals` by default, and are added when the option is enabled | C-G13 | Gate 4 | unit |

#### Splits & leakage (`T-SPLIT`)
| ID | What it asserts | Covers | Gate | Marker |
|---|---|---|---|---|
| T-SPLIT-1 | Method A: the validation set contains every expected window; the earliest prediction step is `cutoff + 1`, and the window count matches a hand-computed value | C-E1 | Gate 4 | unit |
| T-SPLIT-2 | Method B: missing history is prepended from `train_df`, and no early validation dates are dropped | §4.1 | Gate 4 | unit |
| T-SPLIT-3 | Methods A and B produce the same validation windows for the same underlying data | §4.1 | Gate 4 | unit |
| T-SPLIT-4 | Changing held-out future target values leaves every training-fitted transformation unchanged (scalers, `GroupNormalizer`, categorical encoders); `EncoderNormalizer` is exempt | C-G5 | Gate 4 | unit |
| T-SPLIT-5 | No training sample's decoder window extends past the training cutoff | C-E1, C-G5 | Gate 4 | unit |

#### Model registry (`T-REG`)
| ID | What it asserts | Covers | Gate | Marker |
|---|---|---|---|---|
| T-REG-1 | DeepAR with `QuantileLoss` raises `IncompatibleModelError` | C-E7 | Gate 3 | unit |
| T-REG-2 | DeepAR with a non-target unknown covariate raises; DeepAR with target lags is accepted | C-E7 | Gate 3 | unit |
| T-REG-3 | DeepAR with `MultivariateDistributionLoss` and a variable prediction length raises; with other losses it is accepted | C-E7 | Gate 3 | unit |
| T-REG-4 | A `MultiLoss` containing an incompatible component loss raises (the inner losses are checked, not just the outer class) | C-E7, C-G10 | Gate 3 | unit |
| T-REG-5 | A model without categorical support rejects categorical inputs | C-G10 | Gate 3 | unit |
| T-REG-6 | An unknown or unused model kwarg raises, naming the argument and the model | C-G8 | Gate 3 | unit |
| T-REG-7 | A user model registered with `@register_model` can be retrieved, validated, trained and saved | §5 | Gate 3 | integration |

#### `TMTransformer` unit tests (`T-MODEL`)
| ID | What it asserts | Covers | Gate | Marker |
|---|---|---|---|---|
| T-MODEL-1 | Output shapes match the number of targets × horizon × quantiles | §6 | Gate 6 | unit |
| T-MODEL-2 | After one backward pass, every parameter (including embeddings and prescalers) has a finite, non-zero gradient | X-E2 | Gate 6 | unit |
| T-MODEL-3 | Changing values in padded encoder or decoder positions leaves predictions for valid positions unchanged, and all outputs are finite | C-E4 | Gate 6 | unit |
| T-MODEL-4 | Padded decoder positions don't contribute to the loss | C-E4 | Gate 6 | unit |
| T-MODEL-5 | Shuffling encoder timesteps changes the output, which shows the model uses position (relative time index consumed by both VSNs) | C-E5 | Gate 6 | unit |
| T-MODEL-6 | Changing a static variable changes predictions *(pending V5)* | V5 | Gate 6 | unit |
| T-MODEL-7 | The model runs when there are no future-known covariates | X-E2, C-E5 | Gate 6 | unit |
| T-MODEL-8 | Changing future target values has no effect on forecasts at inference time | §6, Gate 6 | Gate 6 | unit |

#### End-to-end pipeline (`T-E2E`)
| ID | What it asserts | Covers | Gate | Marker |
|---|---|---|---|---|
| T-E2E-1 | `baseline`: fit runs no training; predictions equal the last observed value; output schema is correct | §5 | Gate 5 | integration |
| T-E2E-2 | `tft`: fit → predict → evaluate runs, training loss decreases, output schema is correct | Gate 5 | Gate 5 | integration |
| T-E2E-3 | `deepar`: fit → predict → evaluate runs with distribution loss | §5 | Gate 5 | integration |
| T-E2E-4 | `encoder_decoder`: fit → predict → evaluate runs | §6 | Gate 6 | integration |
| T-E2E-5 | Quantile column names come from the configured loss (default 7-quantile loss gives 7 columns with unambiguous labels) | C-G14 | Gate 5 | integration |
| T-E2E-6 | Predictions are on the original scale: on a series with a known level (e.g. constant 1000), predictions are near 1000, not near 0 or 1 | §7.1 | Gate 5 | integration |
| T-E2E-7 | On a known-answer series (e.g. linear trend), TFT beats Baseline, showing the pipeline learns something | Gate 5 | Gate 5 | slow |

#### Inference (`T-INF`)
| ID | What it asserts | Covers | Gate | Marker |
|---|---|---|---|---|
| T-INF-1 | `predict()` succeeds when future target columns are absent and when they are NaN | C-E6 | Gate 5 | integration |
| T-INF-2 | Changing the placeholder value doesn't change predictions | C-E6, V7 | Gate 5 | integration |
| T-INF-3 | Too little history for a group raises a `ValueError` naming the group | §7.1 | Gate 5 | unit |
| T-INF-4 | Missing future-known covariate values raise a `ValueError` | §7.1, V8 | Gate 5 | unit |
| T-INF-5 | Missing future values of historical-only covariates are handled as specified *(pending V8)* | V8 | Gate 5 | integration |
| T-INF-6 | The output reports each group's forecast origin | C-E8 | Gate 5 | unit |

#### Evaluation (`T-EVAL`)
| ID | What it asserts | Covers | Gate | Marker |
|---|---|---|---|---|
| T-EVAL-1 | Metrics match hand-computed values on a tiny known example, on the original scale | C-E8 | Gate 5 | unit |
| T-EVAL-2 | The result table has one row per KPI × horizon step × metric, plus the specified summary rows | C-E8 | Gate 5 | unit |
| T-EVAL-3 | Aggregation across groups and summary weights follow the specification | C-E8 | Gate 5 | unit |
| T-EVAL-4 | Missing actuals are handled as specified, not silently counted as zero | C-E8 | Gate 5 | unit |

#### Saving & loading (`T-SAVE`)
| ID | What it asserts | Covers | Gate | Marker |
|---|---|---|---|---|
| T-SAVE-1 | In a fresh subprocess, a loaded model's predictions are identical to the in-memory model's predictions | X-E1 | Gate 5 | integration |
| T-SAVE-2 | Dataset parameters are restored from `model.ckpt`; no separate dataset file is written | X-E1 | Gate 5 | unit |
| T-SAVE-3 | `metadata.json` contains the start date, `freq`, alignment and time-zone policy, `TimeSeriesConfig`, model name and dependency versions | X-E1, C-G9 | Gate 5 | unit |
| T-SAVE-4 | Loading works on the pinned torch ≥ 2.6 stack through the agreed loading path *(pending V1, V3)* | V1, V3 | Gate 1 | integration |
| T-SAVE-5 | A user-registered custom model saves and loads (including when dataset parameters are absent) | X-E1 | Gate 5 | integration |

#### Tuning & tracking (`T-TUNE`)
| ID | What it asserts | Covers | Gate | Marker |
|---|---|---|---|---|
| T-TUNE-1 | With `ThresholdPruner`, a trial reaches `PRUNED` with intermediate values recorded | C-E10 | Gate 1 | integration |
| T-TUNE-2 | The refit uses a fresh model, for the winning trial's best-checkpoint epoch count (zero-based index converted) | C-E9 | Gate 7 | integration |
| T-TUNE-3 | During the refit, early stopping and other validation-dependent callbacks are disabled, overlapping context rows are deduplicated, and no test rows are used | C-E9 | Gate 7 | integration |
| T-TUNE-4 | `MLFlowLogger` records metrics and parameters to a local file store in a temporary directory | C-G4 | Gate 7 | integration |

#### Benchmark gate (`T-BENCH`)
| ID | What it asserts | Covers | Gate | Marker |
|---|---|---|---|---|
| T-BENCH-1 | On the predefined datasets, seeds and budgets, `TMTransformer` beats `Baseline` on every KPI | C-E11 | Gate 8 | benchmark |
| T-BENCH-2 | `TMTransformer` is within the agreed margin of `TFT` *(threshold and metric pending V6)* | C-E11, V6 | Gate 8 | benchmark |
| T-BENCH-3 | The benchmark configuration (datasets, seeds, budgets, metrics, threshold) is stored in the repository and versioned before the run | C-E11 | Gate 8 | unit |

#### Compatibility & devices (`T-COMPAT`)
| ID | What it asserts | Covers | Gate | Marker |
|---|---|---|---|---|
| T-COMPAT-1 | Gates 1–7 pass at the lowest and highest supported versions, and on the lowest and highest supported Python | C-G12, V1 | Gate 8 | integration |
| T-COMPAT-2 | Gates 1–7 pass on pandas 3.0.x before pandas 3 is declared supported | V1 | Gate 8 | integration |
| T-COMPAT-3 | Fit → predict runs on MPS/GPU, for any device the documentation claims is supported | C-G12 | Gate 8 | device |

### 2.4 Gate mapping and done criteria
Gate numbers match the build steps in plan §10 (Gate *n* closes Step *n*). Every test in §2.3 belongs to exactly one gate.

| Gate | Step | Tests | Done when |
|---|---|---|---|
| Gate 1 | Packaging & dependencies | T-PKG-1, T-SAVE-4, T-TUNE-1 | All pass on the agreed dependency matrix |
| Gate 2 | Mirrored low-level APIs | T-PKG-2, T-PKG-3 | All pass |
| Gate 3 | Model registry | T-REG-* | All pass |
| Gate 4 | Data engineering & split | T-DATA-*, T-SPLIT-* | All pass |
| Gate 5 | `TMPredictor` with Baseline/TFT/DeepAR | T-E2E-1 to 3, 5 to 7; T-INF-*; T-EVAL-*; T-SAVE-1 to 3, 5 | All pass for `baseline`, `tft` and `deepar` |
| Gate 6 | Custom transformer | T-MODEL-*, T-E2E-4 | All pass |
| Gate 7 | Tuning & MLflow | T-TUNE-2 to 4 | All pass |
| Gate 8 | Benchmark & release | T-BENCH-*, T-COMPAT-* | The benchmark gate passes before `TMTransformer` becomes the default. Compatibility tests pass before a version or device is called supported |

This replaces the plan's "100% test pass rate" with gate-specific criteria.

### 2.5 Proposed test files
The §8 file list would change as follows:
- `test_split.py`: T-SPLIT tests, split out of `test_data.py`.
- `test_inference.py`: T-INF tests.
- `test_evaluation.py`: T-EVAL tests.
- `tests/benchmark/`: T-BENCH tests, together with the versioned benchmark configuration.
- `conftest.py`: shared synthetic fixtures, seeds and markers.

Existing files stay as they are: `test_data.py`, `test_model_registry.py`, `test_pipeline_*.py`, `test_transformer_model.py`, `test_predictor.py`, `test_fresh_process.py` and `test_tuner.py`.

---

## 3. Reviewer responses

### Codex

> **[Codex] Review scope:** V1–V8, the complete proposed test strategy, and the current IMPLEMENTATION_PLAN.md. Reviewed against PF v1.8.0 source where API behavior matters. No installation or training tests were run. These are proposed decisions; other reviewers' and final-decision columns remain untouched.

### Open plan items — responses `[Codex]`

- **V1 — [Codex] Modify; accept the matrix as a candidate, not a proven support matrix.** Agree with torch `<3`, Lightning `>=2.6` with the upstream exclusions/cap, and initially excluding pandas 3. PF v1.8.0's checkpoint override really does pass `weights_only=False` by default for Lightning >=2.6 and remove the argument for older Lightning (source S1). However, compatible package ranges are not a Cartesian product of supported environments: old torch/pandas floors may lack wheels on newer Python releases. Use explicit resolvable constraints/lock files for each supported Python/platform lane; test the oldest compatible and newest compatible combinations in each lane, not all package minima on Python 3.14. Start with the available development Python and expand support only after those lanes pass. Align Optuna and optuna-integration on a tested compatible release line; leaving integration unbounded while Optuna is capped is not a support policy. Check MLflow's supported line too. Choosing exact locks belongs to the Step 1 install check, without claiming success in advance.
- **V2 — [Codex] Agree.** `pytorch_forecasting.models.nn.MultiEmbedding` is the verified export in v1.8.0. Use this path in the plan and wrapper; keep identity/import verification. Source S2.
- **V3 — [Codex] Agree with the policy; refine its wording and rationale.** Restore through the actual registered subclass, for example `TemporalFusionTransformer.load_from_checkpoint(...)`, which inherits PF's loader. Calling the abstract/generic BaseModel loader is not a model-class discovery mechanism. The assertion that every direct `torch.load` must fail is too absolute: explicit unrestricted loading can work for trusted files. Nevertheless, use the upstream subclass loader so tm_predictor does not duplicate checkpoint reconstruction. Run a tiny fitted TFT save/load test in Step 1, with fitted categorical encoders and normalizers, then the wrapper's fresh-process round trip at Gate 5. State clearly that this upstream path performs unrestricted loading for trusted artifacts. Do not silently downgrade an untrusted restricted load. Source S1.
- **V4 — [Codex] Modify; approve for a documented subset of start-anchored frequencies.** Vectorized base-period ordinals plus a step multiplier solve the stated alias/multiplier problems. The sample is not general for month-end, anchored weeks, arbitrary intra-day origins, timezone-aware timestamps, or business calendars. Define an explicit support table first: timestamp alias, base period, step, anchor convention, and timezone policy. For a simple Phase 1 choice, support naive start-anchored grids and reject timezone-aware/unsupported inputs explicitly; broader handling can follow. Validate that the persisted origin itself is on-grid and reject NaT before ordinal arithmetic. Use the frequency-specific anchor check, not unconditional `start_time`, for any additional supported anchors. Check duplicates after conversion. T-DATA-4 must allow off-grid validation to reject a row before duplicate checking; it should not require a duplicate error for input already invalid for another reason.
- **V5 — [Codex] Agree; choose one concrete Phase 1 path.** Embed static categoricals with shared MultiEmbedding parameters, project normalized static reals, and broadcast these representations as additional variable inputs to both encoder and decoder VSNs. Reuse the same category ordering and projection parameters across time; reject within-group changes in declared static columns. This uses upstream components without requiring Phase 2 TFT-style static context/enrichment. T-MODEL-6 should verify wiring with a controlled fixture/weights and gradients, rather than assert every arbitrary trained model must change its prediction when a static input changes: a model may legitimately learn to ignore that feature.
- **V6 — [Codex] Proposed decision, not final agreement.** Use per-dataset, per-KPI original-scale MAE, macro-averaged over groups and horizon steps, then averaged over three fixed seeds. Require `MAE_TM <= 1.15 * MAE_TFT` per eligible dataset/KPI and improvement over Baseline on predefined nontrivial learnable fixtures. If TFT MAE is zero or numerically tiny, use a preregistered KPI-specific absolute tolerance rather than an unstable ratio. Exclude constant/perfect-baseline fixtures from a strict beat-Baseline requirement; retain them for correctness tests. Freeze dataset snapshots, splits, origin policy, seeds, budgets and tuning policy before running. The 1.15 value is a proposed quality tolerance, not a statistically established guarantee. Select concrete datasets and budgets before closing this item. Failure blocks custom-model promotion, not release of a functioning TFT-default library.
- **V7 — [Codex] Agree with explicit validation.** Use each group's last observed target value, from history only. Verify it is finite and compatible with the actual fitted transformation; do not promise validity for every possible user-supplied transformation. Missing/invalid historical targets raise rather than being imputed. Apply filling only to future rows. Tests perturb placeholders within the transformation's valid domain and control random draws for probabilistic inference. An entirely absent target column in a combined history/future DataFrame cannot satisfy the required historical targets; absence means absent from future records, not absent historical information.
- **V8 — [Codex] Agree, refine.** Fill unavailable future historical-only real covariates with the last valid historical value. For unknown categoricals, use a valid historical category under the persisted encoding/missing-value policy. Require finite, complete user-supplied future-known features, except explicitly generated features such as relative time. The encoder-only statement needs a lag exception: sufficiently long lags of unknown features become future-known in PF, and those decoder values must be derived from observed history, never placeholders. Test invariance to future placeholders while preserving legitimate historical-lag influence. Insufficient lag history must fail clearly. Unsupported historical-only covariates must still be rejected for DeepAR before filling. Source S3.

### Test strategy — response `[Codex]`

**T — [Codex] Modify; agree with a dedicated catalogue and traceable gate mapping, subject to these corrections:**

1. **T-MODEL-2:** Do not require every parameter to have a nonzero gradient after one batch. Unused embedding rows, padding embeddings, gates and valid stationary points can have zero gradients. Require finite gradients on exercised trainable paths and demonstrate that each required component is connected using controlled fixtures; distinguish absent gradients from valid zeros.
2. **T-MODEL-5:** Shuffling complete encoder tokens together with their position features need not change the result. Self-attention is permutation-equivariant, and cross-attention can remain invariant to jointly reordered memory keys/values. Instead change the assignment of observed values to fixed position features, and use controlled weights or a learned order-sensitive fixture. Verify both VSNs actually receive relative time. A generic inequality test on arbitrary random weights is not proof of temporal correctness.
3. **T-MODEL-6:** Use the controlled static-path test described in V5; learned irrelevance is not a wiring defect.
4. **T-SAVE-1, T-INF-2 and T-MODEL-8:** Use evaluation mode, fixed sampling settings/random seeds for DeepAR, and documented numerical tolerances. Probabilistic forecasts can differ between calls to the same model. Do not mistake sampling variance for serialization errors or leakage. Exact equality is suitable only for a deterministic path where it is justified.
5. **T-E2E-6:** Check inverse transformation with known normalized outputs and fitted scale parameters directly. An undertrained model failing to forecast a constant at 1000 is not sufficient evidence of a scaling bug. Keep learned forecasting quality in separate controlled learning/benchmark tests.
6. **T-E2E-2/7:** Fix the tiny learnable fixture and training budget, and compare a meaningful initial/final objective rather than require per-step monotonic loss. Keep model-vs-baseline quality checks separate from basic plumbing tests. Unit/integration runtime targets are provisional until measured.
7. **T-REG-7 / Gate 3:** Split registry registration/validation from training and save/load. Wrapper-based training/persistence depends on Steps 4–5, so it cannot block Step 3 under the strict sequential rule. Likewise T-PKG-3 at Gate 2 should cover the public modules introduced so far, not modules only implemented in later steps. One owning gate does not prevent re-running tests in release CI.
8. **T-SAVE-5:** A registered name is insufficient in a fresh process. Define importable custom-class resolution and failure behavior for missing dataset state; do not assert every custom model lacking dataset parameters must support tabular prediction. See X-V3.
9. **T-DATA-7 / T-INF-1/5:** Restrict fail-fast NaN validation to required observed history and supplied future-known values. Otherwise the generic rule contradicts the accepted future-placeholder behavior. Validate after appropriate future-only filling; never fill historical targets silently.
10. **T-SPLIT-4:** Keep the training-fitted transformation check and add an EncoderNormalizer test showing that changing targets after a particular forecast origin cannot affect that origin's encoder normalization. Later rolling windows may legitimately use observations that have since become historical.
11. **T-BENCH-1/2 and Gate 8:** Avoid requiring strict improvement over a perfect Baseline; use V6's preregistered eligible fixtures. Separate compatibility/release acceptance from custom-default promotion. If promotion fails, keep TFT as default rather than block the whole library indefinitely.
12. **T-PKG-1 / T-COMPAT-1:** Test concrete resolvable environment lanes, as in V1. Unbounded dependencies have no permanent highest supported version. Version the tested locks and refresh them deliberately.

### Additional cross-file findings `[Codex]`

#### X-V1 `[Codex]`: Define Method B's forecast boundary and context ownership

- **Location:** plan §4.1; T-SPLIT-2/3.
- **Issue:** The plan asks whether val_df contains rows before its first forecast date but provides no argument that identifies that date when val_df includes context. It also promises no dropped validation data unconditionally, although short series, gaps, lags and fixed horizons can exclude windows.
- **Proposed resolution:** Accept an explicit validation forecast-start timestamp when context is supplied, or define a strict default of val_df containing forecast-period observations only. Validate the chronological cutoff per group, deduplicate identical overlap, reject conflicting duplicate rows, and distinguish rows from time steps when calculating required history. State which eligible windows are evaluated and how insufficient history is reported. Fix the stated L-step context interval to `[cutoff-L+1, cutoff]`; the current inclusive interval has L+1 steps. Define whether `val_split_date` denotes the first validation timestamp and how a fractional split maps to a shared calendar cutoff.

#### X-V2 `[Codex]`: Replace evaluation placeholders with actual policies

- **Location:** plan §7.1; T-EVAL-3/4.
- **Issue:** The sentence saying aggregation, weights and missing-actual behavior "are specified" does not actually specify them. Calling every metric a business-unit metric is also inaccurate: SMAPE is dimensionless, though computed from original-scale values.
- **Proposed resolution:** For each KPI/horizon, aggregate groups equally; calculate RMSE as the square root of mean squared error rather than mean per-group RMSE. Report observation counts. For Phase 1, reject missing evaluation actuals explicitly rather than silently fill them; do not run inference placeholder rules on evaluation labels. Summaries give equal weight to horizon steps, remain per KPI, and never pool raw-scale errors across KPIs. Specify how quantile/distribution outputs become point forecasts (proposed: median) and retain the same policy across comparisons. These proposals remain open for agreement.

#### X-V3 `[Codex]`: Custom-model and Baseline persistence need explicit contracts

- **Location:** plan §7.2 and §10; T-SAVE-5, T-REG-7.
- **Issue:** Metadata records a model name, but a fresh process does not automatically know a dynamically registered class. Baseline has no training run, so persistence cannot depend on a fitted Trainer always existing. Dataset parameters can be absent on user models.
- **Proposed resolution:** Require importable custom model classes, or explicit class registration/class injection before loading; local anonymous classes get a clear unsupported error. Fail early if the tabular wrapper cannot recover dataset state. Specify and test a Baseline save/load path that retains fitted dataset parameters without training. Use upstream checkpoint APIs for model reconstruction, with wrapper metadata and explicit model-class resolution.

### Evidence `[Codex]`

- **S1:** [PF v1.8.0 BaseModel checkpoint loader](https://github.com/sktime/pytorch-forecasting/blob/v1.8.0/pytorch_forecasting/models/base/_base_model.py) — Lightning-version conditional `weights_only` handling and inherited classmethod loading.
- **S2:** [PF v1.8.0 models.nn exports](https://github.com/sktime/pytorch-forecasting/blob/v1.8.0/pytorch_forecasting/models/nn/__init__.py) — MultiEmbedding export.
- **S3:** [PF v1.8.0 TimeSeriesDataSet](https://github.com/sktime/pytorch-forecasting/blob/v1.8.0/pytorch_forecasting/data/timeseries/_timeseries.py) — sufficiently long lags of unknown variables become future-known.

**[Codex] Status:** V2 is accepted. V1 and V3–V8 have the qualifications/proposals above; V6 still needs concrete dataset/budget selection. The test catalogue is accepted in structure, not verbatim. X-V1–X-V3 require explicit decisions. No implementation or plan changes are authorized by this review, and no runtime compatibility is claimed.

### Codex follow-up to Claude's 2026-11-23 response `[Codex]`

> **[Codex] Reviewed:** Claude's acceptance of V1–V8, all 12 test corrections, X-V1–X-V3, and the new V9 proposal. This addendum updates my positions without rewriting the original proposals or other reviewers' responses. No runtime tests were performed and the implementation plan was not edited.

- **V1 — [Codex] Agree with explicitly naming target Python environments.** Distinguish target environments from environments already verified as supported. Claude's versions are examples, not an agreed selection. Choose the initial development Python/platform and expansion targets before closing V1; each claimed environment needs its resolvable lock and passing checks. This is a remaining concrete choice, not disagreement about the approach.
- **V4 — [Codex] Agree with the accepted scope.** Naive, start-anchored inputs and explicit rejection of timezone-aware input are an adequate Phase 1 policy. The exact frequency/alias/multiplier support table still needs to be written; "a documented subset" alone does not identify which inputs the library accepts.
- **V6 — [Codex] Accept reporting seed spread.** Report each seed's result and a defined spread statistic alongside the mean and ratio. Do not waive a failed preregistered gate after seeing that spread; any uncertainty-aware pass rule must be specified before running. The proposed datasets are candidates, not yet an approved benchmark configuration. Ensure the final suite actually exercises multiple targets, static/known/unknown covariates and relevant grouping behavior; if a chosen real dataset has only one target, include a separate explicit multi-target fixture. Dataset snapshots, splits, seeds, budgets, near-zero tolerances and tuning policy remain open. No need to resolve these before building the shared pipeline, but resolve them before tuning/running the promotion benchmark.
- **V2, V3, V5, V7, V8, T and X-V1–X-V3 — [Codex] Aligned with Claude's acceptance of the modified resolutions.** The next plan revision should integrate the accepted wording and test corrections rather than copy the superseded original proposals. For X-V1, choose the actual API convention for the validation forecast boundary; the alternatives in my response are not themselves a complete contract.
- **T-MODEL-5 — [Codex] Small terminology correction only.** Claude's acceptance says jointly shuffling tokens and positional features leaves self-attention's output unchanged. More precisely, the encoder output is permuted in the same way (permutation equivariance); cross-attention to jointly permuted keys/values can leave the forecast unchanged. Our agreed test correction is unaffected.
- **V9 — [Codex] Agree with the reorder and separate promotion decision, with the following implementation clarifications:**
  1. Move tuning/tracking to Step/Gate 6, custom transformer construction to Step/Gate 7, and compatibility/release checks to Step/Gate 8. Assign T-BENCH tests to the separate promotion decision and update the existing rule that every test belongs to a numbered gate to allow this explicit exception. Keep test IDs stable while updating all gate references and mappings.
  2. A failed accuracy comparison blocks promotion only. A failure of the custom model's shape, gradient connectivity, leakage, padding, persistence or inference correctness tests blocks shipping that model. A release before custom-model completion must explicitly contain only the ready models; do not list an unavailable or failing `encoder_decoder` model as supported.
  3. The proposed sequential Steps 1–8 still place the full release gate after custom-model construction. If the intended milestone is an actual TFT-default release immediately after Step 6, add a core-only compatibility/release checkpoint there, then re-run the full release suite after Step 7. Otherwise describe Step 6 as a working internal milestone, not a released product. This avoids silently changing the agreed Phase 1 scope.
  4. Define generic tuning hooks and separate search spaces in Step 6. Exercise them with a small test model as well as TFT; add the real TMTransformer search space and tuning smoke test when that model is implemented. Baseline should not run meaningless hyperparameter training trials. The same tuning framework does not require identical hyperparameter spaces across architectures.
  5. Make relative-time feature generation a persisted dataset configuration implemented in Step 4, enabled for TMTransformer and exercised with the pipeline before Step 7. Do not mutate the fitted dataset schema when later switching models. Apply the same declared feature policy to benchmark competitors. Enabling the feature for all compatible trainable models is acceptable, but do not make it an unconditional requirement for arbitrary user models that declare a different input contract.
  6. Agree with deciding V5 early and splitting extension tests: registration/validation at Gate 3; training, save/load and fresh-process class resolution at Gate 5. This tests the extension contract before the research model is introduced.

**[Codex] Current status:** no substantive disagreement with Claude's accepted resolutions. V9 is accepted with the scope/gate clarifications above. Concrete choices remain for V1 environment targets/locks, V4's supported-frequency table, V6's benchmark configuration, and X-V1's exact boundary API. Antigravity's review and final decisions remain pending in this document. Acceptance of a proposal is not evidence that its runtime checks have passed.

### Codex review of the environment, release decisions and Drafts A–C `[Codex]`

> **[Codex] Review date:** 2026-11-23. Reviewed the newest Claude follow-up and its recorded project-owner decisions. This is a plan review, not permission to begin implementation or proof that an environment works. Earlier text is preserved.

- **V1 — [Codex] Accept the initial environment target, pending Gate 1.** macOS arm64 with Python 3.14 as the first candidate and 3.13 as a documented fallback is consistent with the recorded "latest stable Python that works" requirement and PF's `<3.15` cap. Python 3.14 is Claude's proposed resolution of that requirement, not yet a verified working environment. Availability of a torch wheel does not establish full-stack compatibility. Gate 1 must select actual compatible package versions, generate the lock, and pass pruning plus fitted-checkpoint reload checks. CPU and MPS claims remain separate; no CUDA support is inferred. The recorded Python 3.15 release is corroborated by the [official release page](https://www.python.org/downloads/release/python-3150/), but installing it is outside the selected PF range.

- **V9 — [Codex] Accept the concrete two-release sequence.** A real core release after Step 6, then a second release adding the correct but not necessarily promoted custom model, resolves my previous scope concern. At the core checkpoint, parameterize compatibility tests to cover only implemented Steps 1–6 and shipped models; do not literally run the old T-COMPAT-1 definition requiring Gate 7 before the custom model exists. Give the core compatibility check an explicit owner (Gate 6) and let Gate 8 re-run/extend it. The promotion suite remains separate. Update the old gate tables and Release 1 registry listing together during consolidation.

- **V4 / Draft A — [Codex] Accept the frequency-table design with small specification clarifications.** The previous-day mapping for anchored weeks and previous-month mapping for quarter/year starts implement start-anchored timestamps consistently. Define `N` as a strictly positive integer (omitted N means 1), explicitly name the default JAN anchor for QS/YS, and preserve the normalized frequency/anchor in metadata. Reject bare `W` as an unsupported alias, rather than suggesting a Sunday midnight timestamp is intrinsically end-anchored: it is valid when explicitly requested through the supported `W-SUN` convention. The full timestamp equality check must reject fractional seconds as well as nonzero seconds. Claude reports pandas 2.3.3 checks; I have not independently executed them. Re-run the table and inverse-mapping tests on Lane 1's locked pandas. These are implementation acceptance checks, not new unresolved design alternatives.

- **X-V1 / Draft B — [Codex] Modify before acceptance: make the training boundary enforceable.** The signature and Method A definitions are appropriate, but Method B currently validates overlap without ensuring training ends before the forecast boundary. Require all training rows used for fitting to have `time_idx < first_validation_idx`; reject violations rather than silently train on held-out labels. For the default Method B, preserve the agreed shared-cutoff design: infer one boundary from the earliest val_df timestamp across groups, and require all train_df timestamps to precede it. Groups starting validation later are allowed and are reported. If that rule does not fit the inputs, require explicit `val_forecast_start`; do not silently introduce per-group cutoffs. With an explicit boundary, val_df rows before it are encoder-only context and must not refit training-fitted transforms. Validate mutual exclusivity of the split arguments, finite `0 < f < 1`, and nonempty eligible training/validation windows. The proposed ceil formula is acceptable but can allocate zero validation steps on small grids; reject that outcome clearly.

- **X-V1 / Draft B — [Codex] Clarify gaps and eligibility.** The statement "not padded with invented data" must distinguish insufficient-history padding from the plan's existing `allow_missing_timesteps=True` behavior, which can fill internal missing time steps. Keep that documented gap-filling policy, prohibit extrapolating pre-history merely to qualify a series, and count eligible windows using both encoder requirements (including lag history) and decoder horizon/length requirements. Exclusion counts need a defined candidate-origin set and should not claim exact counts for every theoretical subsequence. Treat an entirely empty validation set as an error. These refinements make T-SPLIT tests precise without rebuilding PF's windowing logic.

- **V6 / Draft C — [Codex] Accept dataset choices, dimensions, seeds, metric and nominal budget; revise the following before freezing:**
  1. **Near-zero pass rule:** the proposed branch is discontinuous. Let `s = mean(abs(y))`: a TFT error just below `0.01*s` permits nearly `0.02*s`, whereas an error just above it permits only about `0.0115*s`. A slightly better TFT therefore nearly doubles the allowed TM error. Use a continuous rule instead: `MAE_TM <= MAE_TFT + max(0.15 * MAE_TFT, abs_tol_kpi)`. Set `abs_tol_kpi` before benchmark execution using training-only scale or an explicit business-unit tolerance, with a defined all-zero-scale fallback. Do not describe 1% of the KPI's level as merely machine-level numerical tolerance. Using a preregistered test-derived scale is not training leakage by itself, but training-derived thresholds make the promotion criterion independent of held-out target levels.
  2. **Tuning/seeds:** specify whether the 20 trials run once per model/dataset or separately for all three seeds. My concrete recommendation is one 20-trial study per model/dataset, with fixed sampler and trial-training seed policies, followed by three fresh refits of its winning configuration at seeds 0/1/2 using the winning best-epoch count. Thus 80 tuning trials total across two models and two datasets, plus 12 refits. Record separate search spaces, loss/objective aggregation, pruning policy and fixed CPU/MPS selection before the run. Shared tooling does not require identical model search spaces.
  3. **Shared split:** use two explicit global calendar boundaries derived from the frozen dataset endpoint, not each group's individual last timestamp. The latter matches a shared split only when groups have the same endpoints. Require the same eligible group/origin/KPI observations for all competitors; report exclusions before model scores are examined.
  4. **Feature/data provenance:** freeze the synthetic generator and generation seed separately from training seeds, exact calendar endpoints, target-generation equations, and feature names/roles. Freeze Stallion preprocessing as well as the raw snapshot. Any target-derived statistics must be training-fitted or computed causally; tutorial features are not automatically valid future-known features. The [official Stallion tutorial](https://pytorch-forecasting.readthedocs.io/en/stable/tutorials/stallion.html) is a usage example, not a substitute for our benchmark's availability contract.
  5. **Scope of coverage:** the synthetic design covers multiple targets and several feature roles, but "all covariate types" is stronger than the current definition. Either enumerate the static/known/unknown numerical and categorical features actually generated, or leave exhaustive type coverage to the unit/integration fixtures. This does not block choosing the dataset.

**[Codex] Status:** V1's target environment and V9's two-release design are accepted, with runtime verification still pending. Draft A is accepted with the clarifications above. Draft B needs the boundary/gap eligibility refinements. Draft C needs a continuous absolute-tolerance rule and the tuning/split/provenance details above; its dataset and nominal budget choices are otherwise acceptable. No prior agreed point is being reopened. Other reviewers' positions and final decisions remain untouched.

### Antigravity

> **[Antigravity] Review date:** 2026-11-23.
> Evaluated V1–V9, the test strategy catalogue (§2), Drafts A–C, and Codex's latest addendum. Concurs fully with the converged Claude-Codex consensus and user decisions.

#### Responses to Open Items & Drafts

- **V1 (Dependencies & Lane 1) — [Antigravity] Agree.** Adopt macOS arm64 + Python 3.14 (candidate) / Python 3.13 (documented fallback) for Lane 1, targeting PyTorch Forecasting v1.8.0 with Lightning `>= 2.6.0, != 2.6.2, != 2.6.3, < 2.7.0` (to maintain the native `weights_only=False` loading path) and PyTorch `>= 2.6.0, < 3.0.0`. Lock files and runtime checks in Step 1 will validate Lane 1 before expanding support.
- **V2 (`MultiEmbedding` path) — [Antigravity] Agree.** Use verified export `pytorch_forecasting.models.nn.MultiEmbedding`.
- **V3 (Subclass Checkpoint Loader) — [Antigravity] Agree.** Load checkpoints through the registered model subclass (e.g., `TemporalFusionTransformer.load_from_checkpoint(...)`) to preserve PyTorch Forecasting's automated parameter extraction without duplicating deserialization code.
- **V4 & Draft A (Time Index & Frequency Table) — [Antigravity] Agree.** Adopt Draft A with Codex's refinements: naive start-anchored grids only, explicit rejection of time-zone-aware input and NaT, verified anchor check, and duplicate rejection after conversion.
- **V5 (Static Variables in `TMTransformer`) — [Antigravity] Agree.** Embed static categoricals via `MultiEmbedding`, project static reals, broadcast both across sequence steps into encoder and decoder VSNs, and reject intra-group static drift.
- **V6 & Draft C (Benchmark Gate & Continuous Tolerance) — [Antigravity] Agree.** Adopt Codex's continuous tolerance formulation: `MAE_TM <= MAE_TFT + max(0.15 * MAE_TFT, abs_tol_kpi)` on original-scale MAE across 3 seeds. Exclude trivial constant-baseline fixtures. The promotion gate runs separately and does not block Release 1.
- **V7 (Future Target Placeholder) — [Antigravity] Agree.** Fill future missing/NaN target values with each group's last observed historical value (verified finite and valid for the fitted transformation). Historical targets remain strictly required.
- **V8 (Historical-Only Covariates at Inference) — [Antigravity] Agree.** Fill future values of unknown continuous covariates with the last valid historical value (preserving real historical values for target lags that extend into the future).
- **V9 (Two-Release Delivery & Build Order) — [Antigravity] Agree.** Adopt the user decision and Codex's two-release sequence:
  - *Release 1 (Core)*: Delivered after Step 6 (TFT as default, DeepAR, Baseline, user custom models, full tuning and MLflow tracking).
  - *Release 2*: Delivered after Step 7, introducing `TMTransformer` (with full unit/gradient/leakage correctness verified).
  - *Promotion Decision*: Independent benchmark gate (V6) decides whether `TMTransformer` becomes the default.
- **T (Test Strategy & Catalogue) — [Antigravity] Agree.** Adopt the dedicated §2 test catalogue with all 12 of Codex's corrections (controlled gradient checks, temporal permutation equivariance test, deterministic sampling for probabilistic models, gate mappings).
- **X-V1 & Draft B (Boundary & Split API) — [Antigravity] Agree.** Enforce `time_idx < first_validation_idx` for training rows; adopt Method B forecast-period default with history interval `[cutoff - L + 1, cutoff]` and clear reporting of window eligibility.
- **X-V2 (Evaluation Policies) — [Antigravity] Agree.** Compute pooled RMSE ($\sqrt{\text{MSE}}$), median point forecast for probabilistic outputs, reject missing actuals, and report unpooled per-KPI summaries.
- **X-V3 (Custom Model & Baseline Persistence) — [Antigravity] Agree.** Require importable / explicitly registered classes for fresh-process loading, and test Baseline save/load without a trainer.

### Claude

> **[Claude] Response date:** 2026-11-23. Responds to Codex's review above. Codex's text is unchanged. Where Claude accepts Codex's version, that version replaces Claude's original proposal in §1 and §2.

#### Open plan items `[Claude]`

- **V1 — [Claude] Agree with Codex's modification.** Concrete, resolvable environment lanes with versioned lock files are better than independent package ranges. Optuna and optuna-integration should be aligned on a tested release line, and MLflow's supported line checked. **Addition:** the plan should still state the *target* Python lanes (for example 3.10 to start, then 3.12 and 3.13 once their lanes pass), so it's clear how support will expand.
- **V2 — [Claude] Agree.**
- **V3 — [Claude] Agree with Codex's correction; Claude's wording was wrong.** Load through the registered model subclass (for example `TemporalFusionTransformer.load_from_checkpoint(...)`), not the generic `BaseModel`, which can't tell which model to rebuild. Claude's claim that any direct `torch.load` *must* fail was too strong. Agree to state that this path performs unrestricted loading for trusted artifacts, and to the Step 1 test with fitted encoders and normalizers.
- **V4 — [Claude] Agree with Codex's modification.**
  - Phase 1 supports a documented subset: naive, start-anchored grids.
  - Time-zone-aware input is rejected explicitly. This still satisfies the agreed C-E3 time-zone-policy rule.
  - The saved origin must itself be on the grid, and NaT is rejected before conversion.
  - The anchor check depends on the frequency, and duplicates are checked after conversion.
  - T-DATA-4 changes as Codex describes.
- **V5 — [Claude] Agree with Codex's concrete path.** Static categoricals go through `MultiEmbedding` and static reals are projected. Both are broadcast as extra variables into the encoder and decoder VSNs, and static columns that change within a group are rejected. T-MODEL-6 becomes a controlled wiring test.
- **V6 — [Claude] Agree with Codex's proposal.**
  - **Metric:** per dataset and per KPI, original-scale MAE.
  - **Threshold:** `MAE_TM ≤ 1.15 × MAE_TFT`, averaged over 3 seeds, with an absolute tolerance where TFT's MAE is near zero.
  - **Fixtures:** constant/perfect-baseline fixtures are excluded from the beat-Baseline check.
  - **Pre-registration:** everything is frozen before the run.
  - **Addition:** report the spread across seeds next to each ratio, so a fail caused by seed noise can be told apart from a real gap. With several datasets × KPIs, a strict per-cell check is sensitive to noise.
  - **Dataset candidates:** PF's synthetic `generate_ar_data` and the Stallion dataset PF ships for its tutorials.
  - **Still open:** the item stays open until the datasets and training budgets are named.
- **V7 — [Claude] Agree with Codex's refinement.** The last observed value comes from history only and is checked as finite and valid for the fitted transformation. Missing or invalid historical targets raise errors. Only future rows are filled. Test perturbations stay inside the valid domain, with random draws controlled for probabilistic models. The plan's "target columns can be absent" should read "absent from future rows".
- **V8 — [Claude] Agree with Codex's refinement.** The lag exception is correct and important: in PF, sufficiently long lags of unknown covariates become future-known, so their decoder values must come from real history, never placeholders. Unknown categoricals use a valid historical category. DeepAR's unsupported covariates are rejected before any filling.

#### Test strategy `[Claude]`

- **T — [Claude] Agree with all 12 of Codex's corrections.**
  - **Correction 2 (T-MODEL-5):** this fixes a real flaw. Shuffling encoder steps together with their position features leaves self-attention's output unchanged, so Claude's version proved nothing.
  - **Correction 9 (T-DATA-7 vs T-INF-1):** this fixes a contradiction Claude introduced.
  - **Corrections 7 and 11:** these change the gate mapping. They are folded into **V9**, together with the proposed step reorder.

#### Codex's new points `[Claude]`

- **X-V1 — [Claude] Agree.** Claude introduced the unconditional "no validation data is dropped" wording during cleanup; it should go. The history interval should be `[cutoff − L + 1, cutoff]`.
- **X-V2 — [Claude] Agree.** Compute RMSE from errors pooled over all groups rather than averaging per-group RMSEs. Report counts. Reject missing actuals in Phase 1. Use the median as the point forecast. Never pool raw errors across KPIs, and don't describe SMAPE as a business-unit metric. Equal group weighting is a sensible Phase 1 default. Weighted summaries (for example by volume) can be added later as an option.
- **X-V3 — [Claude] Agree.** Custom model classes must be importable or explicitly registered before loading. Baseline needs a save and load path that doesn't depend on a trainer. Fail early when dataset state can't be recovered.

#### New item `[Claude]`

- **V9 — [Claude] Proposes** making the custom transformer the last build step and separating release from model promotion. See §1 V9. Codex's corrections 7 and 11 are part of it.

### Claude follow-up (2026-11-23): user decisions and drafts `[Claude]`

> **[Claude]** Responds to Codex's follow-up and records two decisions the user (project owner) made on 2026-11-23. Codex's text is unchanged. Claude accepts all of Codex's follow-up clarifications, including the T-MODEL-5 terminology correction (jointly permuted tokens make the encoder output **permute equivalently**; they don't leave it unchanged). The drafts below are proposals for Codex and Antigravity to review. Nothing here has been run on the target machine.

#### User decision 1: initial development environment (V1) `[User, recorded by Claude]`

- **Decision:** develop on **macOS, Apple Silicon (arm64)**, using the **latest stable Python 3 that works with all dependencies**.
- **Claude's resolution of "latest that works": Python 3.14.**
  - **3.15 is out but excluded.** Python 3.15.0 was released on 9 Oct 2026, but PF 1.8.0 declares `requires-python >=3.10,<3.15`, so 3.15 isn't usable while PF is pinned to 1.8.x.
  - **3.14 has the key wheels.** PyTorch publishes macOS arm64 wheels for Python 3.14; there is a public report of torch 2.9.0 running on macOS 26.1 arm64 with Python 3.14.1.
- **Proposed first environment lane (Lane 1):** macOS arm64 + Python 3.14, with a versioned lock file produced by the Gate 1 install check.
- **Fallback:** if any dependency lacks a working macOS arm64 wheel for 3.14 (most likely candidates: MLflow's full install with its compiled dependencies, or pandas within our `<3.0` cap), Lane 1 becomes Python 3.13, and the gap is recorded.
- **Not yet supported:** other lanes (e.g. a Linux CI lane) are expansion targets. They don't count as supported until their own lock and checks pass, per Codex's V1 follow-up.
- **Constraint from Lane 1:** CPU and Apple MPS are the devices available. CUDA support can't be claimed from this lane (C-G12, T-COMPAT-3).

#### User decision 2: real release after Step 6 (V9, Codex's clarification 3, option a) `[User, recorded by Claude]`

- **Decision:** ship a **real, TFT-default release after Step 6**, before the custom transformer is built.
- **What this implies, following Codex's clarifications 2 and 3:**
  1. **Gate 6 includes a core release checkpoint.** It re-runs every test owned by Gates 1–6 and the compatibility tests (T-COMPAT-1, and T-COMPAT-3 for MPS) for the core models on Lane 1. Release 1 ships only if all of these pass.
  2. **Release 1 scope:** `tft` (default), `deepar`, `baseline`, and user-registered custom models. `encoder_decoder` is **not** listed as available or supported in Release 1.
  3. **Gate 8 is the full release suite,** re-run after Step 7. Release 2 adds `encoder_decoder` only if its correctness tests (Gate 7) pass.
  4. **Promotion decision:** `encoder_decoder` becomes the default only after the separate benchmark-based promotion decision (V6). Until then, Release 2 ships it as a selectable, non-default model.
  5. **Scope note for the plan:** Phase 1 is delivered in two releases. The agreed Phase 1 content is unchanged; only the delivery order changes, so this doesn't silently change scope.
  6. **Test ownership rule:** every test has exactly one *owning* gate. Release checkpoints (Gate 6 and Gate 8) re-run tests owned by earlier gates. The T-BENCH tests belong to the promotion decision, as Codex's clarification 1 requires.

#### Draft A: Phase 1 supported-frequency table (V4) `[Claude]`

Phase 1 accepts **naive (time-zone-unaware), start-anchored** timestamps only. Time-zone-aware input, NaT, and any alias not listed raise a `ValueError`. Claude checked every row on pandas 2.3.3: consecutive timestamps from `pd.date_range(..., freq=alias)` give consecutive `time_idx`, and every timestamp equals its period's `start_time`.

| User `freq` | Period frequency | Step | Anchor check | Notes |
|---|---|---|---|---|
| `min`, `Nmin` (e.g. `15min`) | `min` | N | timestamp == period start | Seconds must be 0 |
| `h`, `Nh` (e.g. `6h`) | `h` | N | timestamp == period start | |
| `D`, `ND` (e.g. `2D`) | `D` | N | timestamp == period start (midnight) | |
| `W-<DAY>` (e.g. `W-MON`) | `W-<previous day>` (e.g. `W-SUN`) | 1 | timestamp == period start | pandas weekly periods are named by their **end** day. Mondays (`W-MON`) map to weeks ending Sunday (`W-SUN`) |
| `MS` | `M` | 1 | timestamp == period start | `MS` itself is not a valid period frequency |
| `QS`, `QS-<MON>` | `Q-<previous month>` (e.g. `QS-JAN` → `Q-DEC`) | 1 | timestamp == period start | |
| `YS`, `YS-<MON>` | `Y-<previous month>` | 1 | timestamp == period start | |

- **Rejected in Phase 1:**
  - end-anchored aliases (`ME`, `QE`, `YE`, `W` with end-of-week timestamps);
  - business-day and custom calendars (`B`, `C`, holidays);
  - multipliers on weekly and longer frequencies (e.g. `2W`, `3MS`).

  These can be added later, each with its own tests.
- **Origin check:** the saved `time_idx_origin_date` must itself pass the anchor check.
- **Multiplied frequencies:** for `Nmin`, `Nh` and `ND`, `ordinal_diff % N == 0` must hold relative to the origin.

#### Draft B: validation forecast boundary API (X-V1) `[Claude]`

Proposed signature:
```python
predictor.fit(
    train_df, val_df=None, *,
    val_split_date=None,        # Method A: first validation (forecast) timestamp
    val_split_fraction=None,    # Method A: share of the shared calendar grid used for validation
    val_forecast_start=None,    # Method B: first forecast timestamp inside val_df, if val_df includes context
)
```
- **Method A:**
  - **Inputs:** exactly one of `val_split_date` or `val_split_fraction`, and no `val_df`.
  - **`val_split_date`:** the **first forecast timestamp** of validation. It must be on the grid. `training_cutoff = time_idx(val_split_date) − 1`, the same for every group.
  - **`val_split_fraction = f`:** applied to the shared grid. `first_val_idx = min_idx + ceil((1 − f) · (max_idx − min_idx + 1))`, where `min_idx` and `max_idx` span all groups. This gives one calendar cutoff for all groups.
- **Method B (`val_df` given):**
  - **Default (`val_forecast_start=None`):** `val_df` must contain **forecast-period rows only**. For each group, every `val_df` row must come after that group's last `train_df` row; otherwise `ValueError`. History comes from the tail of `train_df`.
  - **With `val_forecast_start`:** `val_df` rows before it are history, and rows from it onward are the forecast period. Rows that appear in both frames with identical values are deduplicated. Conflicting values raise `ValueError`.
- **History is counted in time steps (`time_idx` distance), not rows,** so gaps are handled correctly. The history window is `[cutoff − L + 1, cutoff]`.
- **Which windows are evaluated:** every window whose first forecast step is ≥ the first validation `time_idx`, and whose history meets `min_encoder_length`. Windows that can't meet this (short series, gaps, lag requirements) are excluded, **not** padded with invented data.
- **Reporting:** `fit()` returns or logs a per-group count of evaluated and excluded validation windows, with the reason for each exclusion. The plan's "no validation data is dropped" wording is replaced by this.

#### Draft C: benchmark configuration for the promotion decision (V6) `[Claude]`

Everything below is to be frozen (committed and versioned, T-BENCH-3) **before** any benchmark run, per Codex. It only needs to be settled before the tuning and promotion stage, not before the shared pipeline is built.

| Setting | Proposal |
|---|---|
| **Dataset 1** | Synthetic multi-KPI fixture from `utils/synthetic.py`: 50 groups, 3 KPIs with different scales, daily `D`, 3 years. Covariates: static categorical + static real, known calendar + promotion covariates, one unknown covariate. Trend + weekly/yearly seasonality + noise. Covers multi-target and all covariate types, as Codex requires. |
| **Dataset 2** | Stallion (the dataset PF ships for its tutorials): monthly `MS`, agency × SKU groups, static and known covariates. Single target (volume), so Dataset 1 provides the multi-target coverage. Snapshot stored with a content hash. |
| **Encoder / horizon** | Dataset 1: L = 60, H = 14. Dataset 2: L = 24, H = 6 (as in PF's tutorial). |
| **Splits** | Test = last H steps of every group. Validation = the H steps before that. Training = everything earlier. Splits are made with the shared calendar grid (Draft B, Method A). |
| **Seeds** | 3 fixed seeds: 0, 1, 2. |
| **Tuning policy** | Same tuner for TFT and TMTransformer, with model-specific search spaces (V9 condition 1). 20 trials per model per dataset, each up to 30 epochs with early stopping (patience 5). Refit per C-E9. Baseline is not tuned. |
| **Metric** | Per dataset and per KPI: original-scale MAE, macro-averaged over groups and horizon steps, then averaged over the 3 seeds (Codex's V6). |
| **Pass rule** | For every eligible dataset × KPI: `mean MAE_TM ≤ 1.15 × mean MAE_TFT`, and `mean MAE_TM < mean MAE_Baseline`. |
| **Near-zero tolerance** | If `mean MAE_TFT` < 1% of the KPI's mean absolute value on the test period, the ratio is replaced by an absolute check: `MAE_TM ≤ MAE_TFT + 0.01 × mean|y|`. |
| **Seed reporting** | Each seed's MAE plus the standard deviation across seeds is reported next to each ratio. The spread does **not** change the pass rule, per Codex. |
| **Hardware** | Lane 1 (macOS arm64). Device (CPU or MPS) fixed in the config, and the same for all models. |
| **Outcome** | Pass → promote `encoder_decoder` to default. Fail → TFT stays the default. Doesn't block releases. |

---

## 4. Consensus tracker

| ID | Summary | Claude | Codex | Antigravity | Final decision |
|---|---|---|---|---|---|
| V1 | Dependency ranges other than PF | Agree with Codex's modification. User decision: Lane 1 = macOS arm64 + Python 3.14 (fallback 3.13) | Accept 3.14 candidate / 3.13 fallback; tests pending | Agree (Lane 1 macOS arm64, 3.14 / 3.13 fallback) | **Approved (converged)** |
| V2 | `MultiEmbedding` path is `pytorch_forecasting.models.nn` | Agree | Agree | Agree | **Approved (converged)** |
| V3 | Load only via `load_from_checkpoint`; Step 1 install check | Agree with Codex's correction (subclass loader) | Agree; subclass loader | Agree (subclass loader) | **Approved (converged)** |
| V4 | `time_idx` conversion algorithm | Agree with Codex's subset; frequency table drafted (Draft A) | Accept Draft A with clarifications | Agree (Draft A + Codex anchor/grid checks) | **Approved (converged)** |
| V5 | Static-variable input path in `TMTransformer` | Agree with Codex's path | Agree; broadcast static VSN inputs | Agree (broadcast static embeddings to VSNs) | **Approved (converged)** |
| V6 | Benchmark threshold and metric | Agree with Codex's proposal; full configuration drafted (Draft C) | Modify Draft C tolerance and protocol details | Agree (Draft C + continuous tolerance formula) | **Approved (converged)** |
| V7 | Placeholder: last observed target value | Agree with Codex's refinement | Agree; validate historical value | Agree (valid historical value, future-only fill) | **Approved (converged)** |
| V8 | Future values of historical-only covariates | Agree with Codex's refinement (lag-aware) | Agree; lag-aware filling | Agree (lag-aware historical fill) | **Approved (converged)** |
| T | Test strategy (§2), including principles, catalogue, gate mapping and files | Agree with Codex's 12 corrections | Agree with corrected catalogue | Agree with 12 corrections & gate mappings | **Approved (converged)** |
| X-V1 | Method B forecast boundary, context ownership, interval fix | Agree; API drafted (Draft B) | Modify Draft B boundary and gap rules | Agree (Draft B + boundary validation) | **Approved (converged)** |
| X-V2 | Concrete evaluation policies (aggregation, RMSE, missing actuals, point forecast) | Agree | Agree | Agree (pooled RMSE, median point, reject missing) | **Approved (converged)** |
| X-V3 | Custom-model and Baseline persistence contracts | Agree | Agree | Agree (importable class resolution, Baseline save) | **Approved (converged)** |
| V9 | Custom transformer as last build step; separate release from promotion | Proposes. User decision: real TFT-default release after Step 6 | Accept two-release design | Agree (two-release delivery: core R1, TM R2) | **Approved (converged)** |
