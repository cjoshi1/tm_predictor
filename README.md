# tm_predictor

Multi-KPI forecasting toolkit. Core Release 1 is version 0.1.0. See [implementation status](IMPLEMENTATION_STATUS.md) for verified functionality.

## Development setup

Start with Python 3.14 on macOS Apple Silicon.

```sh
python3.14 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python -m pytest -q
```

See the [test plan](TEST_PLAN.md) for gate requirements.

The [core test inventory](TEST_PLAN.md#core-test-inventory) covers 69 acceptance cases with 217 pytest tests in 13 files. All 217 passed on both the editable installation and the [isolated Release 1 wheel](reports/keyed-alignment.md#release-recheck).

## Reproduce Gate 1

The platform lock includes the build backend, runtime and test dependencies. Use an empty environment for a clean installation of the project wheel.

```sh
python3.14 -m venv .venv-replay
lock=requirements-macos-arm64-py314.lock
.venv-replay/bin/python -m pip install -r "$lock"
.venv-replay/bin/python -m pip install --no-build-isolation --no-deps .
.venv-replay/bin/python -m pip check
TM_VERIFY_LOCK="$lock" .venv-replay/bin/python -I -m pytest -q tests/test_environment.py
```

The CPU tests train a tiny TFT for one step, reload its locally generated checkpoint, prune one Optuna trial and read a metric back from a temporary SQLite MLflow store. Only load trusted checkpoints.

## Low-level APIs

These imports expose the original PyTorch Forecasting classes. You can pass them directly to upstream code.

```python
from tm_predictor.data import GroupNormalizer, TimeSeriesDataSet
from tm_predictor.losses import MultiLoss, QuantileLoss
from tm_predictor.metrics import MAE, MultiHorizonMetric
from tm_predictor.models.nn import GatedResidualNetwork, MultiEmbedding
```

## Model registry

`list_models()` includes `tft` (default), `deepar` and `baseline`. Validate the effective PF dataset settings before creating a dataset or starting a tuning trial. The same function accepts an existing dataset or its saved `get_parameters()` dictionary.

```python
from tm_predictor.models import get_model, get_capabilities, list_models, validate_model

settings = dict(target="sales", time_varying_unknown_reals=["sales"],
                max_encoder_length=12, max_prediction_length=3)
options = validate_model("tft", settings, attention_head_size=2)
model_class = get_model("tft")
# Once a matching PF dataset is available, use model_class.from_dataset(dataset, **options).
```

Use a string for one target and an ordered list for multiple targets. Explicit multi-target losses use PF `MultiLoss` in that order. DeepAR requires distribution losses and identical target lag sets with every lag at least the maximum forecast length. Baseline accepts target-only inputs and is constructed directly with `get_model("baseline")()`.

Register a PF BaseModel subclass with `register_model("my_model", MyModel, capabilities=caps)` or `@register_model("my_model", capabilities=caps)`. Inspect its declaration with `get_capabilities("my_model")`. Declare custom settings explicitly in the factory or constructor signature. Validation raises `IncompatibleModelError` for unsupported combinations and unused arguments.

## Prepare training and rolling validation data

Use one frame for training and validation. Reserve a separate frame for testing. This example builds PF datasets without training a model.

```python
import pandas as pd
from tm_predictor.data.dataset import DataPipeline

frame = pd.DataFrame({
    "store": "A", "date": pd.date_range("2024-01-01", periods=15),
    "sales": range(1, 16),
})
pipeline = DataPipeline(
    time_col="date", freq="D", group_ids=["store"], target_cols=["sales"],
    max_encoder_length=5, max_prediction_length=3,
)
split = pipeline.fit(frame, val_split_date="2024-01-11")
print(split.validation.dataset.decoded_index)  # Forecasts start Jan 11, 12 and 13
print(split.validation.report.summary)
```

Choose exactly one of `val_split_date` (first allowed forecast timestamp) or `val_split_fraction` (fraction of inclusive calendar steps, rounded down). Every series shares the earliest origin and split. Supply timezone-naive period starts at an explicit frequency such as `15min`, `6h`, `2D`, `W-MON`, `MS`, `QS-FEB` or `YS-JUL`. See the [calendar contract](IMPLEMENTATION_PLAN.md#42-shared-calendar-aware-time_idx-c-e3).

- Pass PF feature lists and length bounds to the pipeline. Omitted minimum lengths equal their maxima. Integer KPIs become continuous targets. Historical numerical covariates can carry forward within a series. Existing target and future-known numerical cells must be finite. Supply future-known values available at the earliest origin using them. The pipeline cannot detect later revisions.
- Group IDs identify series. Include a group key in `static_categoricals` to learn a separate embedding. Missing and unseen categorical features use ID 0. Pass an ordered `MultiNormalizer` for explicit multi-KPI normalization. Full-key standard group normalization needs two actual training rows per series to fit. A series excluded from fitting can subsequently use fallback scales.
- PF builds the windows and fills internal missing timestamps. Generated labels keep ordinary weight. The pipeline manages split boundaries, deterministic lengths within bounds and gap filling. It rejects conflicting settings. The low-level PF constructor has [different defaults](IMPLEMENTATION_PLAN.md#46-dataset-configuration-reference--pf-180).
- Inspect either partition's `report.requested`, `counts`, `excluded`, `requirements`, `windows` and `fills`. Group keys are tuples in declared order. The summary counts unique filled labels and repeated occurrences separately. Its percentage divides occurrences by all forecast labels across KPIs, excluding padding. If no windows qualify, catch `tm_predictor.data.split.NoEligibleWindows` and inspect its `report`.
- Reuse frozen preprocessing with `pipeline.transform(frame, first_prediction_idx=split.first_val_idx)` for rolling validation. Include the required history. This data API expects complete observations. Use the predictor below for missing future targets.

## Fit, predict, evaluate and reopen a predictor

This example trains the last-value Baseline by fitting preprocessing only. It reserves the last three dates for an independent evaluation.

```python
import pandas as pd
from tm_predictor import TMPredictor

df = pd.DataFrame({
    "store": "A", "date": pd.date_range("2024-01-01", periods=23),
    "sales": range(1, 24),
})
predictor = TMPredictor(
    model="baseline", time_col="date", freq="D", group_ids=["store"],
    target_cols=["sales"], max_encoder_length=5, max_prediction_length=3,
)
predictor.fit(df.iloc[:20], val_split_date="2024-01-15")

request = df.astype({"sales": float})
request.loc[20:, "sales"] = float("nan")
points = predictor.predict(request)
print(points)  # 20 at each of the three horizons
result = predictor.evaluate(df)
print(result.by_horizon, result.summary)
print(result.forecasts, result.report.summary)

predictor.save_checkpoint("store-bundle")
restored = TMPredictor.load_checkpoint("store-bundle")
pd.testing.assert_frame_equal(points, restored.predict(request))
```

- Select `model="tft"` (default), `"deepar"`, `"baseline"` or a registered class or name. Pass PF dataset settings and model arguments directly. For example, TFT accepts `hidden_size=16, attention_head_size=2`. Set `max_epochs`, `batch_size` and Lightning `trainer_kwargs` for training. The default is one CPU device. Inference runs on CPU.
- Each group's last supplied date ends its forecast. Supply the history plus one row per future grid step. Keep historical targets and required future-known values complete. Prediction fills missing future targets and historical-only features from that group's history, without changing the caller's frame. Inspect `predictor.reports["prediction"]` for coverage and exclusions.
- Output includes the group keys, original timestamp, `forecast_origin`, `horizon`, `target_kpi` and `prediction`. Direct point heads return their values. For quantile heads, include 0.5 in the loss. Use `predict(request, quantiles=True)` for TFT's configured levels or DeepAR's 0.1, 0.5 and 0.9. A list selects levels explicitly. DeepAR draws `n_samples` (default 100) for all levels together and uses PF's sample median. Reset the torch seed immediately before each call and keep batch and sample counts fixed to compare sampled runs.
- Evaluation requires actual targets in existing rows. It scores internal PF-filled dates, with provenance in `result.report.fills`. Each KPI receives per-horizon and overall MAE, RMSE, dimensionless SMAPE and counts. Scores use original units and equal group and horizon weights. `result.forecasts` pairs each prediction with its actual.
- **Open trusted bundles only.** Loading deserializes Python objects. Register custom classes before reopening. Trained models use `model.ckpt`, Baseline uses `dataset.pt`, and both use `metadata.json`. The saved bundle restores forecasting state. Trainer callbacks and logger instances are runtime settings. Keep the source checkpoint available when copying a reopened trained bundle with `save_checkpoint`.

## Tune and track a model

Use the training and validation frame only. Keep test rows separate until evaluation. With the example data above, this runs two TFT trials and fits a fresh model using the winning settings.

```python
tft = TMPredictor(
    time_col="date", freq="D", group_ids=["store"], target_cols=["sales"],
    max_encoder_length=5, max_prediction_length=3, batch_size=8, max_epochs=3,
)
study = tft.tune(
    df.iloc[:20], val_split_date="2024-01-15", n_trials=2, seed=42,
    search_space={"hidden_size": [8, 16], "attention_head_size": [1, 2]},
    tracking_uri="sqlite:///trials.db", experiment_name="store-sales",
)
print(study.best_params, study.best_trial.user_attrs["best_epoch"])
print(tft.evaluate(df).summary)
```

- The search minimizes the lowest checkpointed validation loss in each trial. TFT and DeepAR have separate default spaces. Supply a mapping of model arguments to categorical choices or a callable accepting an Optuna trial and returning model arguments. Provide an explicit space for registered models. Pass an Optuna `sampler` or `pruner` to customize the study.
- `refit_best=True` rebuilds preprocessing on the original training and validation rows together. It trains fresh weights for the winning zero-based epoch plus one. Combined fitting removes trial callbacks, training limits and the validation scheduler. Use `refit_on="train"` to preserve the holdout or `refit_best=False` to keep the predictor unchanged. The default refit replaces the predictor only after successful training.
- Baseline returns an empty study. With no completed trial, the predictor stays unchanged and there is no best trial. Check trial states before reading `best_trial` when pruning.
- Tracking is optional. A supplied `tracking_uri` enables one Lightning MLflow run per trial. Find it through `trial.user_attrs["mlflow_run_id"]`. Completed runs include the best loss and epoch. Trial checkpoints are temporary. Save the refitted predictor with `save_checkpoint` for later use.

## Core release verification

The core wheel targets TFT (default), DeepAR, Baseline and registered PF models. The custom transformer is deferred to Release 2. The verified platform is macOS arm64 CPU with Python 3.14.0 and the [platform lock](requirements-macos-arm64-py314.lock). MPS, CUDA, Linux and other Python versions remain unverified. See the [Gate 6 report](reports/gate6.md) for wheel build and clean-install commands.
