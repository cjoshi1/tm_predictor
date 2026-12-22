# Implementation Plan: `tm_predictor`

`tm_predictor` is a general-purpose, multivariate time-series prediction framework engineered for multi-KPI forecasting. It wraps and directly re-exports the battle-tested infrastructure of **PyTorch Forecasting (v1.8.0)**, **PyTorch Lightning** (`lightning.pytorch`), **Optuna**, and **MLflow**, providing a high-level automated tabular interface alongside a **custom feature-tokenized causal temporal transformer**.

The [test plan](TEST_PLAN.md) defines the acceptance criteria for each gate. The [architecture specification](custom_architecture_recommendation.md) defines the custom model. The [archived feedback](archive/feedback_implmentation_plan.md) records earlier proposals and decisions for historical reference only.

Downstream forecasting applications install `tm_predictor` directly without needing to manage, configure, or directly import underlying PyTorch Forecasting dependencies.

---

## 1. Guiding Engineering Principles

> [!IMPORTANT]
> **Core Principle — Reuse Before Building**:
> Always verify whether a capability is already available in PyTorch Forecasting before building it. If PyTorch Forecasting or PyTorch Lightning already provides a feature, normalizer, metric, loss, neural network block, or training loop, **we reuse or wrap it directly**. Custom code is strictly reserved for capabilities that do not exist upstream.

### 1.1 Capability Audit: Reused vs. Built Components (PF 1.8.0 Target)

| Component | Strategy | Source | Description & Justification |
| :--- | :---: | :--- | :--- |
| **Sliding Windows & Batching** | **REUSE** | `pytorch_forecasting.data.TimeSeriesDataSet` | Native sliding window, lagging, continuous/categorical splits, and PyTorch `DataLoader` generation. |
| **Target Normalizers** | **REUSE** | `pytorch_forecasting.data.encoders` | Re-export of `GroupNormalizer`, `TorchNormalizer`, `EncoderNormalizer`, `MultiNormalizer`, `NaNLabelEncoder`. Automatic selection remains available to compatible built-in models. The initial custom model explicitly uses frozen `GroupNormalizer` and `MultiNormalizer`; `EncoderNormalizer` is future review only. |
| **Leakage-Free Validation** | **REUSE** | `TimeSeriesDataSet.from_dataset(..., min_prediction_idx=...)` | Uses `predict=False` for rolling validation. Transformations fitted on training data (scalers, `GroupNormalizer`, categorical encoders) are reused unchanged; `EncoderNormalizer` legitimately re-fits on each historical encoder window for models that support it (`C-G5`); it is not initially supported by `TMTransformer`. |
| **Missing Timesteps in Time Index** | **REUSE** | `TimeSeriesDataSet(allow_missing_timesteps=True)` | Built-in support for time series with interval gaps without crashing. |
| **Unseen Categoricals** | **REUSE** | `NaNLabelEncoder(add_nan=True)` | Robust out-of-vocabulary handling during validation and inference. |
| **Multi-KPI Losses** | **REUSE** | `pytorch_forecasting.metrics.MultiLoss` | Combines model-compatible component losses with default weights of 1 or caller-supplied weights in target order; no custom weighting algorithm. |
| **Quantile & Point Losses** | **REUSE** | `pytorch_forecasting.metrics` | `QuantileLoss`, `MAE`, `RMSE`, `SMAPE`, `MAPE`, `PoissonLoss`. |
| **Evaluation Metrics** | **REUSE** | `pytorch_forecasting.metrics` | Native multi-horizon evaluation metrics (`MAE`, `RMSE`, `SMAPE`, etc.). |
| **Neural Net Primitives** | **REUSE** | `pytorch_forecasting.models.temporal_fusion_transformer.sub_modules` | Reusable blocks: `VariableSelectionNetwork` (VSN), `GatedResidualNetwork` (GRN), `GatedLinearUnit` (GLU), `InterpretableMultiHeadAttention`. |
| **Categorical Embeddings** | **REUSE** | `pytorch_forecasting.models.nn.MultiEmbedding` | Reuse in the custom tokenizer with explicit `hidden_size` widths. Also expose through the low-level API. |
| **Training Engine & Devices** | **REUSE** | `lightning.pytorch.Trainer` | Multi-GPU / Apple MPS / CPU training, gradient clipping, early stopping, learning rate finder. |
| **Model Weights & Dataset State** | **REUSE** | `BaseModel.on_save_checkpoint` / `on_load_checkpoint` | **X-E1**: PyTorch Forecasting's `BaseModel` already saves and restores `dataset_parameters` inside the Lightning checkpoint. |
| **Prediction Visualizations** | **REUSE** | `BaseModel.plot_prediction` | Built-in prediction interval plots. *(Note: `plot_interpretation` is TFT-specific; attention plots for `TMTransformer` are scheduled for Phase 2).* |
| **Pluggable Model Registry** | **BUILD** | `tm_predictor.models.registry` | Universal model factory with upfront `ModelCapabilities` validation. |
| **High-Level Orchestrator** | **BUILD** | `tm_predictor.predictor.TMPredictor` | High-level tabular API converting DataFrames to `TimeSeriesDataSet`, managing training, and returning clean DataFrames. |
| **Companion Metadata Manager** | **BUILD** | `tm_predictor.predictor` | Companion `metadata.json` storing wrapper settings (`time_idx_origin_date`, `freq`, alignment and time-zone policy, `TimeSeriesConfig`, library versions, model name). |
| **Custom Feature-Causal Transformer** | **BUILD** | `tm_predictor.models.transformer` | Feature-specific tokenizers, shared within-step feature attention with summary-token extraction, direct temporal sequence assembly, and one shared causal temporal backbone with a point forecast head. Uses standard PyTorch transformer layers. |

---

## 2. Scope & Roadmap

* **Phase 1 (Current Scope — MVP)**:
  - Multi-KPI time-series forecasting.
  - Mirrored low-level PyTorch Forecasting APIs under `tm_predictor.*`.
  - Pluggable Model Registry (`tft` [initial default], `encoder_decoder`, `deepar`, `baseline`, user custom models).
  - High-level `TMPredictor` interface (`.fit()`, `.predict()`, `.evaluate()`).
  - single-DataFrame split with a shared calendar cutoff (§4.1).
  - Global calendar-aware `time_idx` with one shared start date across all series (`C-E3`).
  - Group-wise forward filling of historical numerical covariates and validation of remaining required inputs.
  - Pipeline-first verification (validating pipeline with `Baseline`/`TFT` before custom transformer).
  - Initial custom architecture includes learned position/phase embeddings, within-step feature attention, and causal temporal self-attention; no separate static context vector.
  - A separate `compare_models.py` promotion decision before making `TMTransformer` the default; benchmark failure does not block a TFT-default release.
  - Two deliveries: core Release 1 after Step 6; Release 2 adds the custom model after Step 7 correctness checks and Gate 8. Release 2 does not imply the future/v2 architecture enhancements below.
  - Optuna hyperparameter tuning (`optuna-integration`) and MLflow metric tracking.
  - Checkpoint persistence reusing `BaseModel` dataset parameters alongside companion `metadata.json`.
* **Phase 2 (Future Scope)**:
  - **Calendar-aligned lags for lag-capable models (next version).** Support offsets on the configured time grid and define how to handle a missing source timestamp while preserving the original gap information for reporting.
  - Additional imputation strategies beyond group-wise forward filling.
  - Quantile forecasts and compatible QuantileLoss support for the custom model.
  - TFT-style variable encoder and prediction lengths for TMTransformer, including temporal padding. Follow §4.8 for variable training and validation windows and complete inference horizons.
  - Multi-origin rolling backtesting API (`evaluate(n_origins=...)`) and MASE metric (`C-G6`).
  - `make_future_frame()` helper utility (`C-G7`).
  - Review additional architecture alternatives only after evaluating the initial shared causal backbone.
  - Additional registry models (N-HiTS, TiDE, TimeXer) (`C-G11`).
  - Standalone FastAPI REST serving runner (`tm-predictor serve`).
* **Future Review (No v2 Commitment)**:
  - **Seasonal naïve benchmark (future).** Compare each forecast step with the latest available observation from the same seasonal position, such as the previous Monday for a daily series with weekly seasonality. Define the seasonal period, insufficient-history and gap rules before adding this comparison. Keep the current three-model benchmark and promotion criteria unchanged.
  - **Predefined benchmark population.** Before running models, use their history and lag requirements to identify common eligible groups and origins. Freeze the expected forecast keys, report exclusions and require complete coverage from every competitor.
  - **Exclude windows with filled labels (Option B).** Consider using PF's dataset filter with original timestamp membership to exclude training and validation windows containing any generated forecast label. Retain eligible windows with gaps confined to history.
  - **Configurable evaluation weights.** Consider optional group and horizon weights in a future version. Keep both uniform in v1.
  - **Separate evaluation metrics.** Consider reporting scores over all labels and over originally observed labels alone. V1 produces one set of scores including PF-filled labels.
  - Model-aware numerical missingness: preserve original availability through PF preprocessing/windowing and select learned missing tokens instead of treating filled values as observed. Reuse upstream facilities where possible; finite dataset placeholders may still be necessary, and raw NaNs must not reach scaling or attention. Include gap-row mask alignment, observed-only fitting, representative missingness during training/retraining, and dedicated tests. This does not change the timestamp-gap policy in §4.3 or enable future unknown feature tokens. See architecture §9.
  - Optional separate post-summary history/future `Linear(hidden_size, hidden_size)` projections. They may adapt shared summaries to the differing input distributions, but are unnecessary for width alignment and add parameters without demonstrated benefit. Keep direct summary inputs initially; evaluate projections as an ablation with matched splits and training/tuning budgets before adoption.
  - `EncoderNormalizer` for the custom model, including its implications for strict historical causality.
* **Dropped Scope**:
  - Anomaly detection and Time-series classification.

---

## 3. Architecture & Workflow

```mermaid
flowchart TD
    subgraph DownstreamApp["Downstream Forecasting Applications"]
        DF[Pandas DataFrame\nRaw Time-Series Data]
        UserChoice{"User API Level"}
        DF --> UserChoice
        UserChoice -->|High-Level Automated| TMP[tm_predictor.TMPredictor]
        UserChoice -->|Low-Level Granular Control| LowLevel["tm_predictor.data / .losses / .models\n(Mirrored PyTorch Forecasting APIs)"]
    end

    subgraph TMPredictorFramework["tm_predictor Package"]
        TMP --> Config[TimeSeriesConfig & ModelKwargs]
        TMP --> ChronoSplit[Chronological Split & Context Manager]
        ChronoSplit --> PF_TSDS[tm_predictor.data.TimeSeriesDataSet]
        LowLevel --> PF_TSDS

        subgraph ModelRegistryModule["Pluggable Model Registry (tm_predictor.models)"]
            Registry["Model Registry & Capabilities Validator\nget_model(name_or_class)"]
            PFTFT["PyTorch Forecasting TFT\n('tft' - Initial Default)"]
            CustomED["tm_predictor Custom Transformer\n('encoder_decoder' - Release 2, Non-default Until Promotion)"]
            PFDeepAR["PyTorch Forecasting DeepAR\n('deepar')"]
            PFBaseline["PyTorch Forecasting Baseline\n('baseline')"]
            UserCustom["User Custom Models\n(@register_model / custom_model_class)"]

            Registry --> PFTFT
            Registry --> CustomED
            Registry --> PFDeepAR
            Registry --> PFBaseline
            Registry --> UserCustom
        end

        TMP --> Registry
        LowLevel --> Registry
        PF_TSDS --> Registry

        subgraph TrainingAndTuning["Training, Tuning & Logging"]
            Registry --> PL_Trainer[lightning.pytorch.Trainer]
            TMP -.-> Optuna[Optuna + optuna-integration Tuner]
            TMP -.-> MLflow[MLflow Experiment Tracker]
            Optuna --> PL_Trainer
            PL_Trainer --> MLflow
        end

        subgraph OutputAndInference["Inference & Checkpoint Persistence"]
            PL_Trainer --> Bundle["Checkpoint Bundle (X-E1)\nmodel.ckpt (Weights + PF dataset_parameters)\n+ metadata.json (origin, freq, config)"]
            Bundle --> Predict["Direct points or PF quantiles (median for probabilistic forecasts)"]
            Predict --> PredictionsDF[Pandas DataFrame\nForecasts with Group IDs, Timestamps, Loss-derived Quantiles]
        end
    end
```

---

## 4. Data Engineering & Chronological Split Contract

### 4.1 Single-DataFrame chronological split

**Future-known inputs across all models.** The caller supplies one value per full group key, timestamp and field. It must have been available at every forecast origin that uses it as a future-known input, including the earliest such origin. This applies to training, rolling validation, prediction, evaluation and benchmarks. PF reuses that value across overlapping windows. Neither PF nor the wrapper can verify its publication time from this frame.

For example, a January 10 promotion announced at 10% before January 7 and revised to 30% on January 8 cannot be supplied as 30% to a January 7 forecast. For a frame spanning both origins, supply the original plan consistently or omit the field from future-known inputs if no common value was available. An observed promotion can still be a historical-only feature. The wrapper performs no revision lookup.

For training with validation and for tuning, supply one DataFrame covering training and validation only. Keep test data separate. Choose exactly one split argument.

```python
predictor.fit(df, val_split_date="2025-01-11")
# Alternatively
predictor.fit(df, val_split_fraction=0.2)
```

Use one boundary across all groups, including groups with different start dates, end dates or gaps.

- **Date.** `val_split_date` is the first allowed validation forecast timestamp. Require an on-grid date and set `first_val_idx` to its shared time index.
- **Fraction.** For finite `0 < f < 1`, count the inclusive grid from the earliest to the latest timestamp across all groups at the configured frequency. Include internal gaps and count each time step once regardless of row count. Reserve the final `floor(f × N)` grid steps for validation. Convert the fraction’s string representation to a decimal before arithmetic. Binary floating-point subtraction can shift the cutoff by one step at exact boundaries. For January 1–10, 70% reserves January 4–10 and 20% reserves January 9–10 for every group.

```python
from decimal import Decimal

N = max_idx - min_idx + 1
validation_steps = int(Decimal(str(f)) * N)
if validation_steps == 0:
    raise ValueError("val_split_fraction leaves no validation steps")
first_val_idx = min_idx + N - validation_steps
```

Set `training_cutoff = first_val_idx - 1`. Construct the training dataset and fit preprocessing only on rows with `time_idx <= training_cutoff`. Apply the minimum observation rule below to the training copy only. Pass the full indexed frame to PF for validation so it can select historical context and any supported lag context.

**Minimum observations for per-series standard normalization.** A single observation can produce a NaN sample standard deviation in PF even if the series forms no training window. For runs fitting a standard GroupNormalizer by full series key (including a component of MultiNormalizer), count actual source timestamps per complete key after validation and the calendar split, before PF windowing or gap filling. Exclude keys with fewer than two observations from the training copy before fitting any preprocessing. Report the key, observed count, minimum of two and reason under §4.8. Preserve the shared calendar origin and cutoff. Two observations qualify a key for fitting statistics only. PF still determines window eligibility. If filtering leaves no eligible training windows, raise the existing training coverage error.

Keep original rows available as history for validation, evaluation and prediction. Once eligible, excluded keys use the unseen-series path (§4.7) with frozen median fallback and distinct identities. Recompute counts only on a new fit, including an explicit train-plus-validation refit. Never count test rows, placeholders or PF-generated rows.

```python
validation_dataset = TimeSeriesDataSet.from_dataset(
    training_dataset,
    df,
    min_prediction_idx=first_val_idx,
    predict=False,
    stop_randomization=True,
)
```

Evaluate every eligible rolling window starting its forecast at or after the boundary. Later windows may use earlier validation observations as history. Reuse training-fitted preprocessing unchanged, allowing historical-window normalization only for compatible models. Apply §4.8 separately to training and validation. Report partial coverage and raise a clear error if either partition has no eligible windows, including when rounding leaves no validation steps.

### 4.2 Shared Calendar-Aware `time_idx` (C-E3)
The high-level `TMPredictor` requires `time_col` and an explicit `freq`. Use pandas to convert timestamps to integer `time_idx` before constructing the PF dataset. Do not infer frequency. The low-level `TimeSeriesDataSet` retains PF's integer index interface.

| Supported frequency | Required timestamp |
|---|---|
| `min`, `Nmin` | Start of a minute, e.g. `15min` |
| `h`, `Nh` | Start of an hour, e.g. `6h` |
| `D`, `ND` | Midnight, e.g. `2D` |
| `W-<DAY>` | Midnight on the named weekday, e.g. Monday for `W-MON` |
| `MS` | Midnight on the first of each month |
| `QS`, `QS-<MON>` | Midnight on the first day of each quarter, anchored to the specified month (default January) |
| `YS`, `YS-<MON>` | Midnight on the first day of the specified month (default January) |

Accept only timezone-naive timestamps exactly at period starts. Reject missing timestamps in existing rows, timezone-aware values, off-grid values (including fractional seconds) and unsupported aliases with `ValueError`. Exclude bare `W`, end-anchored frequencies, business and holiday calendars, and multipliers on weekly or longer periods.

Use the earliest training timestamp as the shared origin (`time_idx=0`). Validate the origin and count calendar intervals from it across every group. For minute, hourly and daily multiples, require a positive integer `N` and an offset divisible by `N` in base units, then divide by `N`. Count calendar months, quarters and years by their boundaries. Preserve gaps and never restart the index per group.

Sort by all group IDs and then `time_idx`. Reject duplicate group/time keys after conversion. The same timestamp across groups always maps to the same index. With a daily origin of January 1, group A on January 1 and 3 receives indices 0 and 2, while group B on January 2 and 3 receives 1 and 2.

Persist `time_idx_origin_date`, normalized frequency, multiplier, anchor, alignment and timezone policy in `metadata.json`. Reuse this mapping during validation, prediction, evaluation and reload. Gate 4 tests each frequency family, rejected inputs and exact timestamp round trips. Gate 5 verifies the mapping survives reload.

### 4.3 Missing Data, Categorical & Target Injection Rules
- **Integer target conversion.** Before PF dataset construction for training, validation, prediction and evaluation, `TMPredictor` validates declared continuous KPIs and automatically converts integer target columns to `float64` in the working DataFrame. This keeps integer sales counts on the continuous forecasting path when PF selects a normalizer automatically. Preserve business units and existing missing-value and prediction-placeholder rules. Leave group IDs and categorical fields unchanged. This conversion requires no user setting and does not change the model’s `float32` numerical tensor contract.
- **Automatic Target Injection (`C-E2`)**: `target_cols` are automatically added to `time_varying_unknown_reals` if not already present, without duplicates. A target that is also declared as a future-known covariate raises a `ValueError`.
- **Target Normalizer (`C-E2`)**: Compatible built-in models retain `target_normalizer="auto"` and validated overrides. For `TMTransformer`, explicitly configure frozen `GroupNormalizer` per continuous target with `transformation=None` by default and supported per-target transformation overrides, wrapped in `MultiNormalizer` for multiple targets. Fit on training data and reuse at validation/inference. Reject unsupported overrides and prevent automatic selection of `EncoderNormalizer`; it is a future-review candidate, not a v2 commitment.
- **Categoricals.** Reject missing group keys before conversion. For categorical features, use pandas `isna()` before converting values to strings on a working copy. Reject genuine values that stringify to PF’s reserved literal `"nan"` and distinct categories that collapse to the same string (e.g. integer `1` and string `"1"`). Raise `ValueError` naming the field and conflicting value. Convert nonmissing categories to strings and replace only detected nulls (`None`, `np.nan`, `pd.NA`) with `"nan"` before PF fits or transforms the field. This avoids mixed-type sorting failures during vocabulary construction. Apply the same preparation at fit, refit, validation, evaluation and prediction, including after reload. Reuse PF’s `NaNLabelEncoder(add_nan=True)` with reserved ID 0. A required categorical column must exist even when a cell is missing. Keep group identity encoding separate (§4.3) and apply these rules to optional embedding copies. In v1, an unseen category (a value absent from the fitted vocabulary) and an unavailable category (a missing value) share the same reserved encoding and embedding within each selected categorical field. Future unknown fields are excluded before tokenization.
- **Group IDs as model features (`C-G13`)**: `group_ids` identify series. Callers supply each key once. Keep PF’s series identifiers and the keys used to fit and retrieve GroupNormalizer parameters on matching codes for every component of the ordered key. Use standard PF identity encoding without a reserved unknown slot. Never apply the categorical feature encoder to these identifiers.
- **Optional group embeddings** are off by default. When a caller selects a group field as a static categorical, `TMPredictor` creates a collision-safe internal copy and substitutes it in the learned schema exactly once. Only the copy uses `NaNLabelEncoder(add_nan=True)`. Preserve original group keys in outputs and reports. Persist the source-to-feature mapping and fitted encoders for reload.
- **Missing Timesteps**: Use `allow_missing_timesteps=True` with PF's default forward fill for internal gaps. Keep generated rows in history and include generated forecast labels in training loss, validation and test evaluation (Option A). Do not filter or downweight these windows. This does not fill NaNs in existing rows or extrapolate beyond a series.
- **Filled-label report** — Preserve original group and timestamp keys before PF processing. For each training, validation and test window, compare its forecast timestamps with those keys. Report stage, group, KPI, timestamp, forecast origin, horizon, filled label in original units and fill method. Summarize unique filled labels separately from filled occurrences across overlapping windows, including occurrence counts and percentages of all forecast labels per stage. Keep reporting outside model inputs. Exclude prediction placeholders from this report and from scoring.
- **Numerical cells.** After sorting by the complete group key and time, use pandas `groupby(group_ids)[history_cols].ffill()` on historical-only numerical covariates in existing rows before PF preprocessing. Carry values forward only from earlier observations in the same series. Reject unresolved leading gaps and nonfinite inputs. Never backfill or use future observations. Require actual target cells and future-known inputs to be present in existing rows, except for prediction-only target placeholders. In rolling datasets, restrict this operation to history-only columns. Keep future unknown placeholders separate (§7.1).


### 4.4 Custom-Model Dataset Contract
- Reuse the same static/known/unknown real and categorical categories and batch format as TFT. The adapter selects fields using dataset metadata; it does not recreate windowing, scaling, or categorical encoding.
- Apply the shared availability rule in §4.1. The causal mask cannot detect a later revision stored in an otherwise permitted field.
- **Custom history length.** Require `lags=None` (omission is equivalent). The historical sequence already contains past targets and covariates. With `max_lag=0`, each window requires only `P = max_encoder_length` history steps plus `H = max_prediction_length` forecast steps. For example, `P=7` and `H=3` use seven history steps and three forecast steps, with no extra lag context.
- Set `min_encoder_length=max_encoder_length=P`, `min_prediction_length=max_prediction_length=H`, and disable length randomization for the initial custom model. Validate actual lengths; insufficient context must not silently become a shorter window. Fixed lengths count time steps, not necessarily source rows when the existing gap policy is used.
- V1 passes prepared values and category IDs only. No availability tensors, learned numerical missing vectors or separate unavailable-category IDs are built. Keep the temporal causal mask in every layer.
- Reject grouped categorical variables and categorical targets. Model-aware missingness remains a future review item (§2).

#### Explicit lags for compatible models only (e.g. TFT)

- **TFT.** Retain standard PF lag rules for TFT. For targets and other unknown-source variables, lag `>= H` is future-known and lag `< H` remains historical-only in model input selection. Equality is sufficient; shorter lags are allowed. No custom partial-horizon handling. Already-known source variables retain upstream classification. Preserve legitimate lag values derived from history when filling future placeholders.
- **DeepAR.** Target lags are optional. Require every lag to be at least `H = max_prediction_length` and the same set of lags for every KPI. An omitted target has an empty set. With `H=3`, lag 2 is rejected and lag 3 is allowed.
- **Why DeepAR has a stricter rule.** The [PF DeepAR decoder](https://pytorch-forecasting.readthedocs.io/en/stable/_modules/pytorch_forecasting/models/deepar/_deepar.html) in 1.8.0 replaces lagged inputs with generated predictions when the zero-based step satisfies `idx > lag`. At `idx == lag`, the first lagged value sourced from the forecast horizon can still contain a held-out actual or a prediction placeholder. Controlled tests with `H=3` found that changing only future targets changed forecasts for lags 1 and 2. Lags 3 and 4 were invariant. Keeping every lag at least H ensures its source precedes the forecast horizon. Enforce this in the wrapper without patching PF. Reconsider shorter lags only after verifying placeholder and actual-value invariance on an updated PF version.
- **Lag context in v1.** PF shifts source rows within each group before filling timestamp gaps. A lag of 7 looks back seven source rows, which can span more than seven days on a daily grid. Keep PF's behaviour even when gaps occur. Do not prefill the calendar or reject a series solely because lags and gaps coexist. `max_lag` is the largest lag across all configured variables, or zero without lags. For a full encoder of `P = max_encoder_length` steps on a complete grid, supply `P + max_lag` historical rows per group. With `P=30` and lags 7 and 14, PF uses 14 earlier rows to construct lagged features and passes 30 history steps to the model. For gapped series, use PF's dataset index to determine eligibility.

### 4.5 Configurable Dataset-Generated Features

For each new custom-model training run, default to `add_target_scales=False`, `add_relative_time_idx=False`, and `add_encoder_length=False`. Permit explicit boolean overrides for all three. They are dataset configuration settings, not learned parameters or settings to toggle during a training run or on an existing checkpoint.

- **Target scales enabled**: consume PF-generated `<target>_center` and `<target>_scale` as ordinary static numerical tokens, exactly once per field and for every continuous target. Reuse dataset-transformed values without scaling again. Fit normalizers and generated-feature scalers on training data only. These frozen statistics are an explicit exception to the prohibition on historical-summary static inputs.
- **Target scales disabled**: omit those tokens, but retain `x["target_scale"]` for the framework's inverse output transformation. Original-unit forecasts still recover each series' magnitude. Scale tokens allow the network to condition its normalized predictions on level/variability; improved accuracy is not assumed.
- **Relative time enabled**: include the generated field as a known numerical feature in both historical and future paths. It is disabled by default because fixed-window learned positions already provide step identity relative to the origin.
- **Encoder length enabled**: include the generated field as a static numerical token. It is disabled by default because it is constant with fixed `P`; enabling it does not add variable-length support.
- Construct the adapter schema from the resulting dataset metadata, including enabled generated fields. Do not reject supported overrides, duplicate fields, or silently omit enabled features. Preserve empty static-schema support when generated and caller-supplied static features are absent.
- Save the settings and resulting ordered schema; reuse them for validation, inference, and checkpoint reconstruction. A change that alters the schema requires a compatible new training run.
- Gate 7 checks all boolean combinations at the schema/adapter boundary, multi-target field ordering and uniqueness, and persistence of overrides with equivalent predictions after loading.


### 4.6 Dataset Configuration Reference — PF 1.8.0

This reference covers every `TimeSeriesDataSet` constructor argument, not model, Trainer, tuner, or dataloader arguments. Upstream defaults below were checked against the [versioned constructor source](https://pytorch-forecasting.readthedocs.io/en/v1.8.0/_modules/pytorch_forecasting/data/timeseries/_timeseries.html#TimeSeriesDataSet.__init__). Recheck against the installed version when changing the dependency lock. Tutorial choices are not library defaults.

| Argument | PF constructor default |
|---|---|
| `data` | Required |
| `time_idx` | Required |
| `target` | Required |
| `group_ids` | Required |
| `weight` | `None` |
| `max_encoder_length` | `30` |
| `min_encoder_length` | `None` |
| `min_prediction_idx` | `None` |
| `min_prediction_length` | `None` |
| `max_prediction_length` | `1` |
| `static_categoricals` | `None` |
| `static_reals` | `None` |
| `time_varying_known_categoricals` | `None` |
| `time_varying_known_reals` | `None` |
| `time_varying_unknown_categoricals` | `None` |
| `time_varying_unknown_reals` | `None` |
| `variable_groups` | `None` |
| `constant_fill_strategy` | `None` |
| `allow_missing_timesteps` | `False` |
| `lags` | `None` |
| `add_relative_time_idx` | `False` |
| `add_target_scales` | `False` |
| `add_encoder_length` | `"auto"` |
| `target_normalizer` | `"auto"` |
| `categorical_encoders` | `None` |
| `scalers` | `None` |
| `randomize_length` | `False` |
| `predict_mode` | `False` |

Resolved defaults: unspecified minimum lengths equal their respective maxima; unspecified `min_prediction_idx` uses the earliest supplied time index. Encoder-length `"auto"` enables the feature when minimum and maximum history lengths differ. `randomize_length=False` disables randomization. `None` for encoders/scalers does not mean preprocessing is disabled: PF selects its default transformations.

The following project policies are separate from upstream defaults:

| Setting | Initial custom-model policy | User configuration |
|---|---|---|
| `add_target_scales` | Default `False` | Boolean override for each new run |
| `add_relative_time_idx` | Default `False` | Boolean override for each new run |
| `add_encoder_length` | Default `False` | Boolean override for each new run |
| History lengths | Both set to configured `P` | Choose `P >= 1`; variable lengths deferred |
| Forecast lengths | Both set to configured `H` | Choose `H >= 1`; variable lengths deferred |
| `randomize_length` | Disabled | Length variation unsupported initially |
| `target_normalizer` | Frozen GroupNormalizer per full series key and target, default `transformation=None`; MultiNormalizer for multiple targets | Supported per-target transformations allowed; EncoderNormalizer and automatic selection are not initial custom-model options |
| `variable_groups` | None | Grouped categorical inputs unsupported initially |
| `allow_missing_timesteps` | Existing project gap policy in §4.3 | Does not authorize NaNs in required observations |
| `predict_mode` | Rolling training/validation; last-window inference | Managed by the wrapper's operation |
| `min_prediction_idx` | Chronological split boundary | Managed by the split contract |
| `lags` | `None` required | Reject any non-None configuration |
| Feature lists, encoders, scalers | Dataset metadata and fitted preprocessing | Configurable subject to schema, availability, and frozen-preprocessing rules |

Keep these distinctions in the README configuration guide. Persist the resolved settings with each trained model; generated-feature behavior and override tests follow §4.5. The dataset `weight` column weights observations and is distinct from target-specific `MultiLoss(weights=...)`.


### 4.7 Target Domains, Drift, and Unseen Groups

**Preprocessing fit boundary:** fit GroupNormalizer and other preprocessing on the designated training partition after the §4.1 observation filter, even when some observations occur after an earlier training window's origin. Freeze these fitted objects for held-out validation/test and inference; exclude held-out labels, held-out unknown covariates, and inference placeholders from fitting. Causal forward-pass checks hold preprocessing and model parameters fixed and do not require prefix-only fitting inside the training partition. Training-window results are not historical out-of-sample backtests. Each backtest bundle must be fitted before its evaluated origins; an explicitly configured train-plus-validation refit uses the combined period as training while keeping test data excluded.

- **Per-series scaling.** For each continuous target of `TMTransformer`, use `GroupNormalizer(groups=list(group_ids), scale_by_group=False, transformation=None)` by default. Require the complete ordered series key and joint grouping for every target, including when overriding the transformation. For example, with `group_ids=["store", "product"]`, fit one center and scale per store–product pair for each KPI. Keep this grouping even when group embeddings and `add_target_scales` are disabled.
- **Group ID × KPI normalization.** With sales as the only KPI and ten groups retained for fitting, one `GroupNormalizer` fits ten center–scale pairs on the training partition. For multiple KPIs, use one `GroupNormalizer` per KPI inside `MultiNormalizer` in target order. Ten groups and three KPIs yield thirty fitted pairs. Use the matching pair to normalize each historical target input and restore predictions to original units. Loss labels stay in original units. Other numerical covariates use their own dataset scalers.
- **Default and overrides**: keep `transformation=None` as the GroupNormalizer default. It allows signed forecasts. Support upstream per-target transformation overrides, such as `relu` or `softplus` for constrained outputs, subject to domain validation and integration tests. Continue to use frozen training-fitted normalization; nonlinear transformation does not imply adaptive normalization. Configure multiple targets through ordered MultiNormalizer components.
- **Upstream semantics**: reuse PF transformations and the single framework output-rescaling call. Do not introduce custom clipping or a second inverse. Validate observed values and future placeholders for the chosen domain, including zeros and boundaries. PF 1.8 `log1p` reverses outputs with `exp`, not `expm1`; document and test that behavior. Transformation support must be checked against the locked [PF encoder implementation](https://pytorch-forecasting.readthedocs.io/en/v1.8.0/_modules/pytorch_forecasting/data/encoders.html).
- **Drift**: frozen center/scale values can become less representative after level changes; `add_target_scales` does not update them. Out-of-training-range normalized observations are not inherently invalid, but accuracy must be evaluated on chronological periods containing shifts. Refresh preprocessing and model weights together through retraining when needed. Never silently refit only the scaler or use future labels during inference. EncoderNormalizer remains a future-review candidate without a v2 commitment.
- **Unseen groups**: allow new series with sufficient observed history and required covariates. Reuse GroupNormalizer's upstream fallback derived from medians of fitted group parameters; do not fit new scales at inference. For validation, prediction and evaluation, extend only request-local copies of PF identity mappings with new key values. Keep existing codes stable and verify that normalization lookups agree with PF’s internal group IDs. Discard temporary additions after decoding outputs. Never mutate saved mappings, refit normalizers or grow learned vocabularies. Two new stores retain distinct series IDs even when both use embedding ID 0. A new combination of known key values uses the joint fallback while retaining each component’s known embedding. Report insufficient-history groups as exclusions under §4.8; reject invalid transformation domains and incompatible encoders clearly. No-history cold-start forecasts are outside this contract.
- **Persistence**: save per-target transformations, fitted normalization/fallback state, categorical mappings, and model configuration together. Reuse them for validation, inference, and reload.
- **Verification ownership**: Gate 7 covers mixed per-target transformations, zero/domain boundaries, finite gradients, configured output constraints, and placeholder invariance. It also checks end-to-end unseen-group inference with optional group-ID features and generated scale tokens on/off, unchanged fitted preprocessing during inference, and fresh-process equivalence. The separate benchmark process includes chronological level-shift evaluation, without inventing an unagreed promotion threshold for it.


### 4.8 Window Eligibility and Coverage Reporting

Apply the same eligibility policy to training, validation, prediction, and evaluation: proceed with eligible windows and a structured coverage report when some groups/windows are excluded; raise an operation-level no-eligible-windows error only when none remain. This policy governs insufficient window coverage, not unrelated invalid data, incompatible configurations, or execution failures.

- `TMPredictor` owns reporting and reuses PF's constructed index/decoded metadata. Capture requested groups/origins before filtering and compare with eligible windows. Do not duplicate upstream window generation or rely solely on warnings.
- Report included/excluded groups, eligible window counts, applicable requested origins/windows, and exclusion reasons through a documented report interface and logs. Include available context and required lengths/lag context where relevant. Handle an all-filtered dataset construction failure explicitly without swallowing unrelated errors.
- **Training and rolling validation.** Let `P = max_encoder_length` and `H = max_prediction_length`. For TFT and compatible DeepAR configurations, let PF select encoder and prediction lengths within their respective configured minimum and maximum bounds. Omitted minima equal their maxima. Respect loss restrictions in §5, including fixed prediction lengths for DeepAR multivariate distribution loss. Only real window positions count for coverage and fill reporting. TMTransformer v1 requires exactly P and H in every operation.
- **Prediction and evaluation.** Use PF last-window mode (`predict=True, stop_randomization=True`) on a copy of the fitted dataset parameters. Retain the configured minimum encoder length and require exactly H forecast steps, even when training allowed shorter horizons. Preserve the training configuration for later rolling validation. On a complete grid the minimum history is `min_encoder_length + max_lag` source rows. A full encoder uses `P + max_lag`. For gaps, rely on PF eligibility and §7.1. Never invent history, relax a configured minimum or substitute another model.
- Prediction may return partial group coverage, accompanied by the exclusion report. Verify every included group/origin has all `H` steps and `K` target outputs with unique keys; missing outputs for eligible windows are errors.
- Evaluation computes metrics over eligible forecasts and publishes coverage/counts/exclusions alongside them. Do not imply full-population evaluation. Include PF-generated labels for internal gaps in the single metric set and publish the filled-label report (§4.3). Reject missing actuals in existing rows or outside the supported gap policy.
- Gates 4 and 5 must verify that a gap shared by overlapping forecast windows is counted once as a unique filled label and once per affected forecast occurrence, with the filled value retained in loss or scoring.
- Gate 4 owns eligibility/reporting checks for training and validation. Gate 5 owns prediction/evaluation continuation and zero-coverage checks; Gate 7 adds custom-model integration coverage. Test mixed eligible/short series, zero eligible windows for every operation, lag-related insufficiency, and split-boundary exclusions. Release checkpoints rerun these tests.

---

## 5. Model Registry & Capabilities Contract

Every model in `tm_predictor.models.registry` is registered alongside a `ModelCapabilities` specification to validate configuration compatibility before starting training:

```python
@dataclass(frozen=True)
class ModelCapabilities:
    supports_multiple_targets: bool
    allowed_loss_classes: tuple[type, ...]
    supports_lags: bool
    supports_extra_unknown_covariates: bool # C-E7
    supports_static_categoricals: bool # C-G10
    supports_static_reals: bool # C-G10
    supports_time_varying_known_categoricals: bool # C-G10
    supports_time_varying_unknown_categoricals: bool # C-G10
    requires_constant_prediction_length: bool = False # C-E7
    requires_constant_encoder_length: bool = False
    supports_quantile_output: bool = False
    requires_training: bool = True
    supports_time_varying_known_reals: bool = True
```

The trailing known-real flag lets Baseline reject future-known numerical fields independently of static and unknown fields. The default preserves existing declarations. Use `get_capabilities(name_or_class)` to inspect a registration. Call `validate_model(model, dataset, *, loss=None, output_size=None, quantiles=False, **kwargs)` with PF parameters before construction, including each effective tuning configuration, or with a supplied dataset or restored parameters. It returns validated factory arguments. Use scalar target names for single-KPI automatic sizing because PF treats a singleton list as multi-target while TFT infers dimensions by count.

### Supported Registry Models

| Identifier | Model Class | Multiple Targets | Allowed Loss Families | Covariates Supported | Requires Training | Status |
| :--- | :--- | :---: | :--- | :--- | :---: | :--- |
| `"tft"` | `TemporalFusionTransformer` | **Yes** | QuantileLoss, MultiLoss, MAE, RMSE, SMAPE | Static + Known + Unknown | Yes | **Initial Default** (`C-E11`) |
| `"encoder_decoder"` | `TMTransformer` | **Yes** | MAE, RMSE, SMAPE; MultiLoss with supported point components | Static + Known + Unknown, `lags=None` only | Yes | **Release 2; non-default until promotion** |
| `"deepar"` | `DeepAR` | **Yes** | DistributionLoss, MultiLoss | Static + Known + optional identical target lag sets (each lag ≥ H) (`C-E7`) | Yes | PyTorch Forecasting in-built |
| `"baseline"` | `Baseline` | **Yes** | n/a: point predictor without learned uncertainty; scored with evaluation metrics, not training losses (`C-G10`) | None (`C-G10`) | **No** (Direct inference) | PyTorch Forecasting in-built |

- **Baseline construction.** For one or multiple KPIs, instantiate PF’s `Baseline()` directly during setup and reload. In PF 1.8.0, inherited `Baseline.from_dataset()` can reject multiple targets because the default loss fails the `MultiLoss` check. The wrapper’s `fit()` prepares the dataset and metadata only. Use PF dataloaders and call the model directly on each batch in inference mode. Skip loss configuration, Trainer, optimizer and tuning. For each group and KPI, repeat the last encoder target in original units across all H horizons. Recompute that value at each rolling origin using only history available there.
- Set `supports_lags=False` for `encoder_decoder`. Reject non-None `lags` with `IncompatibleModelError` before dataset construction, including tuning. Validate supplied datasets and saved settings on load. Keep explicit lags available to compatible models under their own restrictions.
- **Capability flags**: set both constant-length flags for the initial custom model and disable its quantile output flag. Explicitly enable quantile output for compatible built-in models; validate the configured loss/output combination as well as the model-level capability.
- **Custom-model restrictions**: fixed history and forecast lengths, point outputs, continuous targets, ungrouped categorical fields, and frozen GroupNormalizer only initially. Validate normalizers and inner MultiLoss components, target/weight order and counts, and output dimensions before training. Quantile output is deferred. Keep `encoder_decoder` as the registry identifier for compatibility; it does not describe the new topology.
- **DeepAR Rule (`C-E7`)**: `supports_extra_unknown_covariates=False` (only targets and target lags allowed). Validate the §4.4 minimum lag and identical per-target sets before dataset construction, including tuning. Recheck supplied datasets and restored configurations. Raise `IncompatibleModelError` identifying DeepAR, the affected targets, lag sets and H. Constant prediction length enforced conditionally when `MultivariateDistributionLoss` is used.
- **Loss validation (`C-E7`, `C-G10`)**: the validator checks the component losses inside `MultiLoss`, not just its outer class, and checks output dimensions against the targets and quantiles.
- **Model-Specific Configurations (`C-G8`)**: Downstream applications pass model-specific kwargs (e.g. `attention_head_size` for TFT, `hidden_size` for TMTransformer) directly through `TMPredictor(..., **model_kwargs)`, which rejects unused arguments. Validation combines the model's `from_dataset()` signature with an explicit list of supported settings and initialization checks, because signature inspection alone can miss parameters passed through `**kwargs`.

---

## 6. The Custom Feature-Causal Transformer (`TMTransformer`)

The authoritative detailed specification is [custom_architecture_recommendation.md](custom_architecture_recommendation.md). Its ordered coding steps are substeps of this plan's custom-model build step. The older VSN encoder/cross-attention decoder topology is superseded.

```mermaid
flowchart TD
    S[Static fields] --> ST[Feature-specific static tokens, broadcast per timestamp]
    P[History: known + observed unknown + past targets] --> PT[Historical feature tokens]
    F[Future: known fields only] --> FT[Future feature tokens]
    ST --> PM[Shared full within-step feature attention; extract summary token]
    ST --> FM[Shared full within-step feature attention; extract summary token]
    PT --> PM
    FT --> FM
    PM --> C[Concatenate summary outputs directly; add learned position and phase embeddings]
    FM --> C
    C --> T[Shared temporal transformer; causal mask in every layer]
    T --> O[Point head on future states: B × H × K]
```

- **Framework boundary**: wrapper subclasses `BaseModelWithCovariates`; the core is an ordinary `torch.nn.Module` receiving only selected model inputs, never the full batch or labels. Consume and serialize metadata injected by `from_dataset` according to the locked PF version.
- **Numerical tokenizer.** Apply a separate TFT-style `nn.Linear(1, hidden_size)` to each scaled field. Its bias supplies the feature identity exactly once.
- **Categorical tokenizer.** Use one shared PF `MultiEmbedding` with explicit `(vocabulary_size, hidden_size)` per field, including the unknown ID in each vocabulary. Set `embedding_paddings=[]`. Select only the required tables by key for each path and add the learned field identities. Stack in schema order. Skip construction when there are no categorical fields. No automatic embedding widths or extra alignment projections.
- Share each known field's parameters across history and future. Apply the same rules to static fields once per sample.
- **Static fields**: tokenize individually and broadcast initial tokens into every timestamp's feature attention. No separate static MLP or compressed context vector. Static and dynamic field lists are disjoint.
- **Feature interaction**: full self-attention within each timestamp, shared between history and future; extract the updated learned summary token after final LayerNorm. Never flatten time and features into a single attention sequence.
- **Temporal core**: concatenate historical/future feature-summary outputs directly, add learned position and phase embeddings, and apply one shared temporal transformer. No post-feature-transformer linear projection or MLP is used. Boolean mask blocks keys strictly after the query in every layer; the diagonal is permitted. A forecast at horizon `h` cannot use future covariates after `h`, directly or indirectly. Historical attention is causal too.
- **Shared width hyperparameter**: `hidden_size=32` by default, with `D = d_f = hidden_size`. Accept positive integer overrides for new training/tuning runs; require divisibility by the attention head count in both stages. Derive tokenizers, summary token, position/phase embeddings, attention widths, and point-head input width from it. Summary outputs already have temporal width and feed directly into sequence assembly without an additional projection. Save the width with model configuration; do not expose independent feature and temporal widths.
- **Initial configuration**: two feature layers and two temporal layers, each with four heads and feedforward width `4 * hidden_size` (128 at the default width); GELU, dropout 0.1, batch-first pre-norm layers, final LayerNorm at each stage. Construct each layer independently. These are starting settings, not measured optima.
- **Position awareness**: learned positions and history/future phase embeddings are implemented initially. Calendar or relative-time fields may be ordinary known features; no VSN-specific relative-time path is required.
- **Output and loss**: direct single-pass normalized point output `[B,H,K]`, with no teacher forcing or prediction feedback. For multiple targets, split into `[B,H,1]` tensors in target order, call framework `transform_output` exactly once, and return `to_network_output`. Keep labels unscaled. Reuse MAE/RMSE/SMAPE and compatible weighted MultiLoss; default target weights are 1. Normalization does not automatically balance original-unit losses.
- **Initial restrictions**: fixed `P` and `H`, no temporal padding, point outputs only. Reject unsupported inputs instead of silently adapting them. Quantile forecasts and variable lengths/padding are future/v2 enhancements; EncoderNormalizer is future review only.
- **Feature-encoder scope and evidence**: the tokenizer and within-step feature transformer are the sole feature encoder; no `feature_encoder` switch or concat variant is planned. Compare Baseline, TFT, and this custom model in the separate benchmark/promotion process, reporting quality, runtime, memory, and parameter count. This evaluates the whole architecture, not the tokenizer's isolated contribution; no tokenizer-versus-concat ablation is required.

---

## 7. Inference Contract & Composite Checkpoint Bundling

### 7.1 Inference Input & Output Contract

**Calendar boundary for both operations.** Each group’s last supplied timestamp must be its intended forecast endpoint. Given its index `end`, the origin is `end - H` and the forecast spans `end - H + 1` through `end`. Count grid steps instead of selecting the last H physical rows. Neither operation extrapolates a missing endpoint. Both permit PF-filled internal history gaps subject to §4.8.

* **Inference Input (`predict(test_df)`)**:
  - For `TMTransformer`, supply `max_encoder_length` historical steps per group. For compatible variable-length models, supply at least `min_encoder_length + max_lag` historical rows on a complete grid, with observed targets and past covariates. Apply §§4.4 and 4.8 for gaps and insufficient history.
  - Require one caller-supplied row for each of the H consecutive forecast timestamps per group with required future-known inputs. Before preparing placeholders or constructing the PF dataset, reject missing horizon rows with a `ValueError` naming the group and missing dates. This avoids silently carrying forward planned promotions or other known inputs. Insufficient history remains a coverage issue (§4.8).
  - **Future target placeholders (`C-E6`).** For every supported model, `predict()` fills missing or omitted future target cells before PF dataset construction. For each group and KPI, repeat its last observed target strictly before the first forecast timestamp across the missing horizon cells. Use the original value in business units. Validate that it is finite and compatible with the fitted transformation. Reject missing or invalid required historical targets with the group and KPI identified. Never borrow from another series, KPI or future row.
  - Keep these placeholders out of preprocessing fit, custom future tokens, loss, evaluation actuals and filled-label reports. Evaluation must preserve actuals separately. The internal PF gap policy in §4.3 remains unchanged.
  - **Future unknown covariates**: `TMPredictor.predict()` owns minimal dataframe preparation before dataset construction. For supported unknown numerical covariates, fill unavailable future values with that series' last valid historical value, checked for finite and transformation-compatible encoding; for unknown categoricals, use a valid historical category. Historical observations and future-known values remain required. Reject model-incompatible covariates before filling (including DeepAR's unsupported extra unknowns). Preserve historical-source lag values; never overwrite legitimate future-known lags with placeholders.
  - **Reuse boundary**: reuse `TimeSeriesDataSet.from_dataset`/`from_parameters`, fitted encoders/scalers, upstream lag generation, dataloaders, and `BaseModelWithCovariates` encoder/decoder field metadata. Apply §4.3 before dataset construction and prepare prediction placeholders only for excluded future fields. The custom adapter excludes future unknown columns before tokenization; they have no future tokens or learned missing representations.
  - **Preparation order and tests**: validate model capabilities and history/future boundaries, forward-fill eligible historical covariates and validate remaining required inputs, fill permitted future-only unknown/target values, then perform dataset validation with frozen preprocessing. Test prediction with missing future unknowns, rejection of unresolved history gaps and missing future-known inputs, categorical compatibility, historical-lag preservation, and invariance to alternative valid placeholders. Placeholders must not affect fitted statistics or any permitted derived feature.
* **Output DataFrame Schema (`C-G14`)**:
  ```
  [group_id_cols..., time_col, forecast_origin, horizon, target_kpi, prediction, (loss_derived_quantiles...)]
  ```
  - The initial custom model returns point predictions only; reject quantile requests and do not fabricate uncertainty columns. For models supporting quantiles, quantile column names are dynamically derived from the configured loss function (e.g. `q_0.02, q_0.1, q_0.25, q_0.5, q_0.75, q_0.9, q_0.98` for PF's default 7-quantile loss).
* **Shared point forecast for prediction and evaluation.** Return direct points for point models. For probabilistic models, populate `prediction` with PF’s native 0.5 quantile per group, horizon and KPI. For TFT quantile heads, select the configured 0.5 output by level. Reject a quantile head missing the median when a point forecast is required.
  - For DeepAR use `model.predict(loader, mode="quantiles", mode_kwargs={"quantiles": [0.5]}, n_samples=n_samples)`. PF 1.8.0’s default prediction mode returns a sample mean. Request additional quantiles together with 0.5 in one call so they share samples. Extract the median from each target’s output without custom aggregation. Keep internal quantiles out of the public columns unless requested.
  - Both operations use the same extraction path and sample count. Score the resulting point column directly within evaluation. Separate stochastic calls may differ unless sampling is controlled. Preserve sampling settings on reload. This leaves training losses unchanged.
* **Single-Origin Evaluation Contract (`C-E8`)**:
  - `predictor.evaluate(test_df)` evaluates one forecast origin per group. Skip the prediction-only completeness check. Keep the original indexed rows and let PF forward-fill internal missing timestamps, including covariates and labels, for eligible windows. Preserve source keys for reporting and PF’s row-based lag semantics. Keep actuals separate from prediction placeholders.
  - Use the shared point forecast above for all three metrics.
  - Compute errors from predictions and actuals on the original scale. MAE and RMSE retain the KPI's units. SMAPE is dimensionless.
  - Report each KPI separately, with a row per horizon and a summary across horizons. Include observation counts and each group's forecast origin, which may differ across groups. Never combine KPIs or apply training loss weights to evaluation.
  - Give each eligible group equal weight within a horizon. Average absolute errors for MAE and individual symmetric percentage errors for SMAPE. For RMSE, average squared errors across groups before taking the square root.
  - Give each horizon equal weight in the KPI summary. Average horizon MAEs and SMAPEs directly. For pooled RMSE, use `sqrt(mean_h(mean_group(error²)))` so the square root is taken only once.
  - Include PF-filled labels for internal timestamp gaps in the single set of scores. Report fill counts separately alongside coverage and exclusions under §§4.3 and 4.8. Reject missing actuals in existing rows and never score prediction placeholders.

### 7.2 Checkpoint State & Metadata (`X-E1`)
- **Trained models.** Use Lightning's native checkpoint writer for `model.ckpt`. PF's `BaseModel.on_save_checkpoint()` stores fitted dataset parameters there. Verify they are present and avoid duplicate preprocessing files. Resolve the saved model identifier through the registry and call the concrete class's `load_from_checkpoint()` with strict weight loading. Let PF manage version-specific loading options.
- **Baseline.** Save `TimeSeriesDataSet.get_parameters()` as the bundle's fitted state alongside the metadata. Reconstruct the dataset with `TimeSeriesDataSet.from_parameters()` and instantiate `Baseline()` directly without fitting a Trainer or requiring a trained checkpoint.
- **User-defined models.** Require registration under the saved identifier before loading in each new process. Raise a clear error for unknown classes, incompatible configurations or missing dataset state.
- **Companion `metadata.json`.** Persist the registry identifier, wrapper settings, calendar origin, frequency, alignment and time-zone policy, and dependency versions. Keep fitted objects in the native serialized state. Only load trusted bundles because restoring fitted objects can execute code during deserialization.
- **Custom reconstruction.** Save the architecture identifier, constructor configuration, ordered feature schema, internal category mappings, target order, losses and weights. Reconstruct modules before strict loading.
- **Fresh-process equivalence.** In `test_fresh_process.py`, require exact restoration of weights, configuration, schema, fitted preprocessing and forecast keys. Compare predictions on the same CPU fixture in evaluation mode using `torch.testing.assert_close(rtol=1e-5, atol=1e-6)`. For sampled predictions, reset the same seed immediately before each prediction and fix the sample count.


---

## 8. Directory & Package Structure

```
tm_predictor/
├── pyproject.toml                     # PEP 517/518 build with PF 1.8.0 compatibility matrix
├── README.md                          # Quickstart, API guide, and examples
├── IMPLEMENTATION_PLAN.md             # Implementation steps and release decisions
├── TEST_PLAN.md                       # Test IDs, fixtures, acceptance criteria and gate ownership
├── custom_architecture_recommendation.md
├── archive/
│   └── feedback_implmentation_plan.md # Historical review
├── tm_predictor/
│   ├── __init__.py                    # Public API exports (TMPredictor, TimeSeriesConfig)
│   ├── config.py                      # Dataclass schema configs for data & model
│   ├── predictor.py                   # High-Level TMPredictor API (fit, predict, evaluate, tune, checkpoint)
│   ├── data/
│   │   ├── __init__.py                # Re-exports: TimeSeriesDataSet, GroupNormalizer, TorchNormalizer, etc.
│   │   ├── dataset.py                 # TimeSeriesDataSet parameter manager (builds parameters)
│   │   ├── feature_adapter.py         # Metadata-driven selection and input validation for custom core
│   │   ├── split.py                   # Chronological split & lookback context manager
│   │   └── preprocessors.py           # Calendar-aware time_idx converter & NaN validation
│   ├── losses/
│   │   └── __init__.py                # Re-exports: QuantileLoss, MultiLoss, MAE, RMSE, SMAPE, etc.
│   ├── metrics/
│   │   └── __init__.py                # Re-exports: MultiHorizonMetric, MAE, RMSE, SMAPE, etc.
│   ├── models/
│   │   ├── __init__.py                # Re-exports: TMTransformer, registry functions, base models
│   │   ├── registry.py                # Model Registry & Capabilities Validator (get_model, register_model)
│   │   ├── feature_schema.py          # Serializable ordered field definitions and validation
│   │   ├── feature_causal_core.py     # Direct summary assembly, position and phase embeddings, causal layers, point head
│   │   ├── transformer.py             # PF wrapper, scale conversion, and framework output
│   │   └── nn/                        # Upstream re-exports and custom feature modules
│   │       ├── feature_tokenizer.py   # Numerical/categorical/static feature tokens
│   │       ├── feature_mixer.py       # Within-step attention and summary extraction
│   │       └── __init__.py            # Re-exports: GRN, VSN, GLU, InterpretableMultiHeadAttention, MultiEmbedding
│   ├── tuning/
│   │   ├── __init__.py
│   │   └── optuna_tuner.py            # Optuna study runner with PyTorchLightningPruningCallback
│   ├── tracking/
│   │   ├── __init__.py
│   │   └── mlflow_tracker.py          # MLFlowLogger wrapper & run metadata logger
│   └── utils/
│       ├── __init__.py
│       ├── evaluation.py              # Per-KPI & per-horizon evaluation metric helpers (C-G14)
│       └── synthetic.py               # Synthetic multivariate multi-KPI generator for tests/demos
├── tests/
│   ├── conftest.py                    # Shared data, seeds and isolated fixtures
│   ├── test_environment.py            # Clean install and native integration
│   ├── test_imports.py                # Public API identity and imports
│   ├── test_model_registry.py         # Registration and capability checks
│   ├── test_data.py                   # Calendar, preprocessing and label provenance
│   ├── test_split.py                  # Rolling windows, leakage and coverage
│   ├── test_split_singleton.py        # Early singleton exclusions
│   ├── test_alignment.py              # Forecast and actual alignment across batches
│   ├── test_pipeline_transformer.py
│   ├── test_predictor.py              # Baseline, TFT, DeepAR and registered models
│   ├── test_inference.py              # Placeholders and forecast keys
│   ├── test_evaluation.py             # Metric calculations and reporting
│   ├── test_transformer_model.py       # Adapter, tokenizer, causality and learning
│   ├── test_fresh_process.py          # Restoration and prediction equivalence
│   ├── test_tuner.py                  # Tuning, refit and tracking
│   ├── test_compatibility.py          # Environment and device checks
│   ├── test_release.py                # Core and full release checks
│   └── benchmark/                     # Separate benchmark tests and versioned configuration
└── examples/
    ├── quickstart_high_level.py       # Minimal end-to-end forecasting script
    ├── advanced_low_level.py          # Low-level granular API usage
    └── compare_models.py              # Separate promotion benchmark: Baseline vs TFT vs TMTransformer (C-E11)
```

---

## 9. Dependencies & Version Policy

### 9.1 Compatibility Matrix
- **Package requirements.** Declare compatible ranges in `pyproject.toml` for downstream installations. Use `pytorch-forecasting>=1.8.0,<1.9.0` and initially test 1.8.0. Finalize Python, PyTorch, Lightning, Optuna, optuna-integration, MLflow, pandas, NumPy and scikit-learn constraints during implementation against the resolved environment.
- **Development environment.** Start with Python 3.14 on macOS Apple Silicon (arm64). If the full dependency set cannot be installed and verified there, document the blocker and test Python 3.13 on the same platform.
- **Development lock file.** Version-control the exact direct and transitive dependency versions for each verified environment. Record the platform, architecture and Python version. Keep these pins separate from downstream package requirements. Refresh and verify the lock when dependencies change.
- **Support policy.** CPU verification is mandatory. Verify Apple MPS separately before claiming support. Linux and CUDA require their own compatibility checks. These are initial targets pending test results.

### 9.2 Version Policy (`C-G9`)
- **v1 API Stability**: We target PyTorch Forecasting's stable 1.8.x release line. Experimental v2 redesign features are explicitly out of scope for Phase 1.
- **Shielding Pattern**: Downstream applications only import `tm_predictor`, insulating them from future upstream PyTorch Forecasting changes.
- **Tested before supported**: dependency ranges are not described as tested until the checks have actually run. Supported dependency combinations are tested (`C-G12`).
- **Recorded versions**: dependency versions are recorded in `metadata.json` with every saved model.
- **Trusted bundles**: loading a checkpoint unpickles fitted encoders and normalizers, so only trusted bundles may be loaded (see §7.2).

---

## 10. Phased Build Steps & Verification Gates

The [test catalogue](TEST_PLAN.md#gate-map) owns case definitions, fixtures and acceptance criteria. Each correctness case has one owning gate. Close a step only after its applicable cases pass, then start the next step. Release checkpoints rerun prior work. Record results and justified exclusions in a [separate run report](TEST_PLAN.md#run-evidence). Benchmark scores affect default-model promotion only.

### Step 1: Packaging & Dependencies Setup
- Configure `pyproject.toml` targeting PyTorch Forecasting 1.8.0.
- Resolve the §9.1 environment and verify clean installation, native PF save/load, Optuna pruning with recorded intermediate values and local MLflow metric readback. Rebuild from the verified lock and repeat the checks.
- **[Verification Gate 1](TEST_PLAN.md#gate-1)** — `T-PKG-1`, `T-SAVE-4`, `T-TUNE-1`, `T-TRACK-1`.

### Step 2: Mirrored Low-Level APIs (`data`, `losses`, `metrics`, `models/nn`)
- Implement verified re-exports from PyTorch Forecasting 1.8.0.
- Re-export `pytorch_forecasting.models.nn.MultiEmbedding` unchanged from `tm_predictor.models.nn`.
- **[Verification Gate 2](TEST_PLAN.md#gate-2)** — `T-PKG-2`–`T-PKG-3`. Check public imports and exact object identity, including `tm_predictor.models.nn.MultiEmbedding is pytorch_forecasting.models.nn.MultiEmbedding`.

### Step 3: Model Registry & Capabilities Validation (`models/registry.py`)
- Implement `register_model`, `get_model`, `list_models`, and `ModelCapabilities`.
- Register `"tft"` (default), `"deepar"`, and `"baseline"`, plus user custom models. Defer registration of `"encoder_decoder"` to Step 7. It is excluded from Release 1.
- **[Verification Gate 3](TEST_PLAN.md#gate-3)** — `T-REG-1`–`T-REG-7`. Validate registration and capability errors before training. Exercise user model training and restoration at Gate 5.

### Step 4: Data Engineering & Chronological Split Pipeline
- Implement calendar-aware `time_idx` with one shared start date, following the §4.2 rules (`C-E3`).
- Implement §4.3 and verify group isolation, chronological fills, rejection of leading gaps, unchanged target and future-known requirements, and reserved ID 0 for missing and unseen categories. Verify collision rejection before PF encoding. Keep prediction placeholders separate (§7.1).
- Separate group identity from optional embedding fields (§4.3). Verify matching PF scale lookups and request-local handling of unseen keys (§4.7) before model training.
- Apply the §4.1 training-only observation filter and report exclusions before fitting preprocessing. Implement single-DataFrame split with a shared calendar cutoff (§4.1) using `predict=False` for validation (`C-E1`).
- Auto-inject target columns into `time_varying_unknown_reals` (`C-E2`).
- Build training and rolling validation coverage and fill reports (§§4.3 and 4.8). Preserve PF lag semantics for compatible models and freeze training-fitted preprocessing for held-out data.
- **[Verification Gate 4](TEST_PLAN.md#gate-4)** — `T-DATA-1`–`T-DATA-14`, `T-SPLIT-1`, `T-SPLIT-3`–`T-SPLIT-10`.

**Gate 4 implementation decisions.** The data API lives in `data.dataset.DataPipeline`. Its partitions pair a PF dataset with coverage derived from `decoded_index`. Keep length randomization off and PF's default gap fill so the reports match sampled windows. For validation use PF `from_parameters` with a request-local copy of the fitted group encoders, equivalent to the reconstruction path in `from_dataset`. Extend the group columns used for scale lookup in the same order as PF's internal identity codes. For lagged non-target reals the default StandardScaler adapter presents PF's lag column to scikit-learn under the fitted source name. It delegates numerical transformation unchanged. Explicit scalers remain caller-controlled.

### Step 5: High-Level `TMPredictor` Engine & Pipeline-First Verification
- Implement `TMPredictor.fit()`, `.predict()`, `.evaluate()`, `.save_checkpoint()`, and `.load_checkpoint()`.
- Implement transformation-safe future target and unknown-covariate preparation in `predict()` (§7.1), reusing upstream preprocessing and lag generation. Gate 5 covers this behavior for TFT; Gate 7 verifies the custom adapter excludes these fields before tokenization.
- Implement the single-origin evaluation rules in §7.1 (`C-E8`).
- Exercise Baseline, TFT, DeepAR and a registered user model through the wrapper. Include inference and evaluation coverage, placeholder invariance, original-scale metrics and the §7.2 fresh-process restoration paths.
- **[Verification Gate 5](TEST_PLAN.md#gate-5)** — `T-E2E-1`–`T-E2E-3`, `T-E2E-5`–`T-E2E-6`, `T-E2E-8`–`T-E2E-9`, `T-INF-1`–`T-INF-9`, `T-EVAL-1`–`T-EVAL-7`, `T-SAVE-1`–`T-SAVE-3`, `T-SAVE-5`–`T-SAVE-6`.

**Gate 5 implementation decisions.** Export `TMPredictor` at package root. Use CPU by default with Lightning trainer overrides for training. Return an Evaluation with `by_horizon`, `summary`, keyed `forecasts` and `report`. Keep stage coverage in `predictor.reports`. Prediction accepts a boolean or explicit quantile levels. True exposes configured TFT levels or [0.1, 0.5, 0.9] for DeepAR. Default sample count is 100. Run direct PF forwards for point and TFT heads and native PF quantile prediction for DeepAR. Retry a direct CPU forward without oneDNN only on the observed primitive-creation runtime error. Exclude groups with a complete horizon and zero history from PF prediction before filling while retaining coverage. Validate restored schema against native PF state. Persist model constructor arguments with the Lightning checkpoint and scalar trainer settings in metadata. A reopened trained model can copy the original checkpoint when saving to a second location. Runtime trainer objects are outside the inference bundle.

### Step 6: Optuna Hyperparameter Tuner, MLflow Logging & Core Release
- Implement Optuna objective with `PyTorchLightningPruningCallback`.
- Implement `predictor.tune(..., refit_best=True)`: refit a fresh model on combined training and validation data for the winning best-checkpoint epoch count (convert zero-based index). Disable validation-dependent callbacks/schedulers for this refit, reapply §4.1 and use each retained original row once, and exclude test data (`C-E9`). A train-only refit may retain validation.
- Reuse Lightning's `MLFlowLogger`; reuse PF's TFT tuning helper where appropriate, not as a universal model tuner.
- **[Verification Gate 6](TEST_PLAN.md#gate-6)** — `T-TUNE-2`–`T-TUNE-5`, `T-REL-1`. Rerun Gates 1–6 and applicable environment and device checks for the core release. Release 1 includes TFT (default), DeepAR, Baseline and registered user models. It excludes the custom transformer.

**Gate 6 implementation decisions.** Core Release 1 is the local 0.1.0 wheel, CPU on the verified macOS arm64 lock only. A shared Optuna objective uses PF model factories, Lightning ModelCheckpoint and PyTorchLightningPruningCallback. The PF 1.8 TFT helper returns the last validation result, whereas T-TUNE-2 selects the minimum checkpoint loss and its epoch. Keep trial checkpoints temporary. Store settings, seed, best validation loss, zero-based epoch and optional MLflow run ID in the trial attributes. Accept a model-specific categorical mapping or a callable producing validated model arguments. Return the Study. Baseline runs no trials and an all-pruned study leaves the predictor unchanged.

The default combined refit starts from original observations, rechecks group eligibility and omits the validation loader. Discard trial callbacks and training limits, retain the PF optimizer and omit validation-monitored schedules during optimizer configuration. PF 1.8 returns an empty scheduler dictionary for disabled patience, which Lightning 2.6 rejects. The train-only alternative retains the split and validation. No test data belongs in either input. Combined bundles record a null first validation index. Use a fresh instance of each metric in user models to keep state independent across trials.

### Step 7: Custom Feature-Causal Transformer Assembly
- Follow the ten ordered substeps in `custom_architecture_recommendation.md`: schema/adapter, tokenizers, static/dynamic feature mixer, causal core, framework integration, regression checks, and persistence.
- Reuse dataset metadata and preprocessing; validate frozen GroupNormalizer, fixed lengths, supported point losses and target weights. During Step 7, register `TMTransformer` as `"encoder_decoder"` once the implementation is ready and before running Gate 7. Keep TFT as the default.
- Verify schema selection, fixed-width embeddings, direct sequence assembly, temporal causality and separate history, future-known and static learning fixtures. Cover per-series normalization, unseen groups, unsupported settings, end-to-end coverage, tuning, refit and persistence. Run component checks in the order specified by the [architecture](custom_architecture_recommendation.md#8-ordered-coding-specification).
- **[Verification Gate 7](TEST_PLAN.md#gate-7)** — `T-ADAPT-1`–`T-ADAPT-4`, `T-TOKEN-1`–`T-TOKEN-4`, `T-MODEL-1`–`T-MODEL-3`, `T-MODEL-5`–`T-MODEL-11`, `T-SCALE-1`–`T-SCALE-4`, `T-LOSS-1`–`T-LOSS-2`, `T-E2E-4`, `T-TUNE-6`, `T-SAVE-7`.

### Step 8: Full Release Suite & Documentation
- **[Verification Gate 8](TEST_PLAN.md#gate-8)** — `T-COMPAT-1`–`T-COMPAT-3`, `T-REL-2`. Rerun the applicable correctness checks from Gates 1–7 and verify supported environments and documentation. Release 2 adds the custom model only after these pass. TFT remains default until the separate promotion decision.
- README must explain §4.8 length defaults, permitted shorter histories, the fixed H inference horizon and TMTransformer’s fixed lengths.
- README must contrast complete prediction horizons with PF-filled internal evaluation gaps and explain the required endpoint (§7.1).
- README must list §4.2 frequencies and alignment rules and illustrate shared indexing across groups.
- README must show both single-DataFrame split options, the shared cutoff and rolling validation context (§4.1). Include the revised promotion example and explain why the caller must check availability across overlapping windows.
- README must explain default `transformation=None`, supported per-target overrides and their domains, frozen-scale drift and joint retraining, and unseen-group fallback with history requirements (§4.7). Explain that callers supply each key once and that optional embeddings can share an unknown code while series remain distinct. Keep EncoderNormalizer labeled future review only.
- README must explain partial-coverage reports and the zero-eligible-window error policy for all four operations (§4.8).
- README must distinguish pandas historical covariate fills, PF timestamp gaps, and excluded prediction placeholders. Explain that v1 retains temporal causal masking and defers per-value availability masks and learned missing tokens.
- README must describe the shared `hidden_size` hyperparameter (default 32), `D=d_f`, and attention-head divisibility constraints.
- README must explain the generated-feature defaults and training-run overrides in §4.5, their input roles, and reuse at inference.
- README must distinguish the custom `lags=None` requirement and `P` history steps from standard TFT lag behavior, including `lag == H`, shorter historical-only lags, and no custom partial-horizon handling. Include `H=3` with lag 2 versus lag 3. Document DeepAR’s identical target lag sets, minimum lag H and the PF 1.8.0 leakage risk (§4.4). Explain row-based shifts across gaps and the full-history calculation in §4.4.
- Document caller responsibility for origin-available future-known values; point-compatible losses and optional target weights; frozen custom-model normalization; fixed sequence lengths; point-only output; future/v2 quantile and padding support; and EncoderNormalizer as future review without a v2 commitment.
- Completion reports must distinguish executed checks from planned checks and list unsupported inputs and deviations.

### Separate Benchmark / Default-Model Promotion Decision

**[Promotion checks](TEST_PLAN.md#promotion)** — `T-BENCH-1`–`T-BENCH-6`. Run `compare_models.py` with Baseline, TFT and TMTransformer on both datasets. Use the development configuration to verify the workflow. Only a complete promotion run after the correctness gates may change the default model.

| Configuration | Optuna trials per neural model and dataset | Maximum epochs per trial | Refit seeds | Promotion eligible |
|---|---:|---:|---|---|
| Development smoke | 2 | 3 | 0 | No |
| Full promotion | 20 | 30 | 0, 1, 2 | Yes |

| Dataset | Frequency and scope | History P | Horizon H |
|---|---|---:|---:|
| Synthetic | Three years of daily data, 50 groups, three differently scaled KPIs | 60 | 14 |
| Stallion | Monthly data, agency × SKU groups, volume as the single target | 24 | 6 |

- **Data.** Use `utils/synthetic.py` with static numerical and categorical fields, known calendar and promotion inputs, historical unknown covariates, trend, weekly and yearly seasonality, and noise. Freeze the generator, equations, feature roles and generation seed independently of training seeds. Record the Stallion snapshot hash and preprocessing. Ensure future-known features are available at the forecast origin.
- **Calendar split.** Freeze the endpoint and boundaries once per dataset (§4.1). Reserve the final H shared calendar steps for testing, the preceding H for validation and all earlier steps for training. Use the same origins, horizons, KPIs and actuals, including PF-filled labels, for every model. Use the listed history lengths for the neural models.
- **Training.** Freeze model-specific search spaces, validation objective, sampler and trial seeds, pruning policy and budgets before running. Use one Optuna study per neural model and dataset. For full promotion, use early stopping with patience 5. Refit each winning configuration from scratch on training plus validation once per listed seed for the winning best-epoch count (§10, Step 6). Keep test data out of tuning and refitting. Baseline requires neither tuning nor training.
- **Run counts.** Across both datasets, development budgets 8 trials and 4 refits. Full promotion budgets 80 trials and 12 refits. Use the same locked dependencies, hardware and verified device (CPU or MPS) for all competitors on macOS arm64.
- Before comparing scores, check that each model and seed returned the same unique forecast keys (group IDs, origin, forecast timestamp, horizon and KPI). If keys differ, report the coverage differences and skip promotion for that run. Ordinary operations retain §4.8 partial coverage. Test with one model missing a group despite identical calendar dates.
- Report original-scale MAE separately for each dataset and KPI, weighting groups and horizons equally (§7.1). Report runtime, memory and parameter count. For full promotion, report each seed’s MAE, its three-seed mean and standard deviation. Use the mean for promotion. The smoke run reports its single seed and never evaluates promotion eligibility.
- For full promotion, require improvement over Baseline on eligible nontrivial fixtures and require every dataset/KPI pair to satisfy `MAE_TM <= MAE_TFT + max(0.15 * MAE_TFT, abs_tol_kpi)`, with KPI-specific absolute tolerances frozen before testing using training-only scales or predefined business units. Define an absolute fallback for all-zero training scales.
- Passing permits promotion of `"encoder_decoder"` to default. Failure keeps TFT as default and does not block either release.
