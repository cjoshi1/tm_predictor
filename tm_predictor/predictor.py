"""High-level forecasting with registered PyTorch Forecasting models."""

from contextlib import contextmanager
from copy import deepcopy
from importlib.metadata import version
from inspect import signature
import json
from pathlib import Path
import shutil

from lightning.pytorch import Callback, Trainer
import torch

from .data import TimeSeriesDataSet
from .data.dataset import DataPipeline
from .data.preprocessors import Calendar
from .data.split import NoEligibleWindows
from .inference import Evaluation, actuals, forecasts, infer, prepare_request, scores
from .models import Baseline, get_model, list_models, validate_model


_SCHEMA_FIELDS = (
    "max_encoder_length", "min_encoder_length", "max_prediction_length",
    "min_prediction_length", "static_categoricals", "static_reals",
    "time_varying_known_reals", "time_varying_known_categoricals",
    "time_varying_unknown_reals", "time_varying_unknown_categoricals",
    "lags", "add_encoder_length", "add_relative_time_idx", "add_target_scales",
)


class _SaveOptions(Callback):
    """Keep constructor settings in the same native state as the model."""

    def __init__(self, options):
        self.options = options

    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        checkpoint["tm_options"] = self.options


@contextmanager
def _refit_optimizers(model, combined):
    """Keep PF's optimizer and independent schedules without a validation monitor."""
    if not combined:
        yield
        return
    configure = model.configure_optimizers

    def training_only():
        config = configure()
        if isinstance(config, dict) and "lr_scheduler" in config:
            schedule = config["lr_scheduler"]
            if isinstance(schedule, dict) and (
                not schedule or str(schedule.get("monitor", "")).startswith("val")
            ):
                return config["optimizer"]
        return config

    model.configure_optimizers = training_only
    try:
        yield
    finally:
        del model.configure_optimizers


class TMPredictor:
    """Fit on one chronological split and forecast the final H steps per series."""

    def __init__(self, *, time_col, freq, group_ids, target_cols, max_encoder_length,
                 max_prediction_length, model="tft", batch_size=64, n_samples=100,
                 max_epochs=10, trainer_kwargs=None, loss=None, **kwargs):
        cls = get_model(model)
        self.model_id = next(name for name in list_models() if get_model(name) is cls)
        self.batch_size = batch_size
        self.n_samples = n_samples
        self.trainer_kwargs = dict(trainer_kwargs or {})
        self.max_epochs = self.trainer_kwargs.pop("max_epochs", max_epochs)
        if any(type(v) is not int or v < 1 for v in (batch_size, n_samples, self.max_epochs)):
            raise ValueError("batch_size, n_samples and max_epochs must be positive integers")
        dataset_args = set(signature(TimeSeriesDataSet.__init__).parameters) - {
            "self", "data", "target", "time_idx",
        }
        settings = {k: kwargs.pop(k) for k in dataset_args & kwargs.keys()}
        self.pipeline = DataPipeline(
            time_col=time_col, freq=freq, group_ids=group_ids, target_cols=target_cols,
            max_encoder_length=max_encoder_length, max_prediction_length=max_prediction_length,
            model=self.model_id, loss=loss, **settings,
        )
        self.options = validate_model(model, self.pipeline.params, loss=loss, **kwargs)
        self.model = None
        self.trainer = None
        self.reports = {}

    def fit(self, df, *, val_split_date=None, val_split_fraction=None):
        pipeline = deepcopy(self.pipeline)
        try:
            split = pipeline.fit(df, val_split_date=val_split_date,
                                 val_split_fraction=val_split_fraction)
        except NoEligibleWindows as error:
            self.reports[error.report.stage] = error.report
            raise
        return self._fit_split(pipeline, split)

    def _fit_split(self, pipeline, split):
        train = split.training.dataset
        options = validate_model(self.model_id, train, **deepcopy(self.options))
        trainer = None
        if self.model_id == "baseline":
            model = Baseline()
        else:
            model = get_model(self.model_id).from_dataset(train, **options)
            defaults = dict(max_epochs=self.max_epochs, logger=False, enable_checkpointing=False,
                            enable_progress_bar=False, enable_model_summary=False,
                            num_sanity_val_steps=0, accelerator="cpu", devices=1)
            config = defaults | self.trainer_kwargs
            config["callbacks"] = [*(config.get("callbacks") or []), _SaveOptions(self.options)]
            trainer = Trainer(**config)
            validation = None
            if split.validation is not None:
                validation = split.validation.dataset.to_dataloader(
                    train=False, batch_size=self.batch_size, num_workers=0)
            with _refit_optimizers(model, validation is None):
                trainer.fit(
                    model,
                    train_dataloaders=train.to_dataloader(train=True, batch_size=self.batch_size,
                                                          drop_last=False, num_workers=0),
                    val_dataloaders=validation,
                )
        self.pipeline = pipeline
        self.trainer, self.model = trainer, model.cpu().eval()
        self.first_val_idx = split.first_val_idx
        self.reports = dict(training=split.training.report)
        if split.validation is not None:
            self.reports["validation"] = split.validation.report
        return self

    def tune(self, df, *, search_space=None, n_trials=10, val_split_date=None,
             val_split_fraction=None, refit_best=True, refit_on="combined", seed=42,
             sampler=None, pruner=None, tracking_uri=None, experiment_name="tm_predictor"):
        """Minimize best validation loss and optionally replace this predictor with a fresh refit."""
        from .tuning.optuna_tuner import tune

        return tune(self, df, search_space=search_space, n_trials=n_trials,
                    split_args=dict(val_split_date=val_split_date, val_split_fraction=val_split_fraction),
                    refit_best=refit_best, refit_on=refit_on, seed=seed, sampler=sampler,
                    pruner=pruner, tracking_uri=tracking_uri, experiment_name=experiment_name)

    def _forecast(self, frame, stage, quantiles=False):
        if self.model is None:
            raise RuntimeError("Fit or load a predictor first")
        pipeline = self.pipeline
        validate_model(self.model_id, pipeline.fitted, quantiles=bool(quantiles), **self.options)
        prepared = prepare_request(pipeline, frame, prediction=stage == "prediction")
        try:
            partition = pipeline._transform_indexed(prepared, stage)
        except NoEligibleWindows as error:
            self.reports[stage] = error.report
            raise
        self.reports[stage] = partition.report
        result = infer(self.model, partition.dataset, model_id=self.model_id,
                       batch_size=self.batch_size, n_samples=self.n_samples, quantiles=quantiles)
        return forecasts(pipeline, partition, result), partition

    def predict(self, test_df, *, quantiles=False):
        """Return original-unit forecasts. Pass True or selected levels for quantiles."""
        return self._forecast(test_df, "prediction", quantiles)[0]

    def evaluate(self, test_df):
        """Score one complete horizon per eligible series using PF decoder labels."""
        points, part = self._forecast(test_df, "evaluation")
        labels = actuals(self.pipeline, part.dataset, self.batch_size)
        keys = [*self.pipeline.groups, self.pipeline.time_col, "forecast_origin", "target_kpi", "horizon"]
        aligned = points.merge(labels, on=keys, how="outer", validate="one_to_one")
        if aligned[["prediction", "actual"]].isna().any().any():
            raise RuntimeError("Unmatched actuals or predictions")
        return Evaluation(*scores(aligned), aligned, part.report)

    def _metadata(self):
        pipeline = self.pipeline
        schema = {key: pipeline.fitted[key] for key in _SCHEMA_FIELDS}
        return dict(
            model=self.model_id, model_class=type(self.model).__qualname__,
            time_col=pipeline.time_col, calendar=pipeline.calendar.metadata,
            group_ids=pipeline.groups, target_cols=pipeline.targets, schema=schema,
            group_features=pipeline.group_features, first_val_idx=None if self.first_val_idx is None else int(self.first_val_idx),
            batch_size=self.batch_size, n_samples=self.n_samples, max_epochs=self.max_epochs,
            trainer_kwargs={k: v for k, v in self.trainer_kwargs.items()
                            if isinstance(v, (str, float, int, bool, type(None)))},
            versions={name: version(name) for name in (
                "tm-predictor", "torch", "pytorch-forecasting", "lightning", "pandas",
                "numpy", "scikit-learn", "optuna", "optuna-integration", "mlflow")},
        )

    def save_checkpoint(self, directory):
        """Write a native checkpoint or Baseline dataset state plus JSON metadata."""
        if self.model is None:
            raise RuntimeError("Fit or load a predictor first")
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        metadata = json.dumps(self._metadata(), indent=2)
        if self.model_id == "baseline":
            torch.save(self.pipeline.fitted, path / "dataset.pt")
        else:
            target = path / "model.ckpt"
            if self.trainer is None:
                if target.resolve() != self._checkpoint.resolve():
                    shutil.copyfile(self._checkpoint, target)
            else:
                self.trainer.save_checkpoint(target)
            if not torch.load(target, map_location="cpu", weights_only=False).get("dataset_parameters"):
                raise ValueError("Checkpoint missing fitted dataset parameters")
        (path / "metadata.json").write_text(metadata)
        return path

    @classmethod
    def load_checkpoint(cls, directory):
        """Only load trusted bundles. PF deserializes fitted Python objects."""
        path = Path(directory)
        meta = json.loads((path / "metadata.json").read_text())
        name = meta["model"]
        model_class = get_model(name)
        if model_class.__qualname__ != meta["model_class"]:
            raise ValueError("Incompatible registered model class")
        baseline = name == "baseline"
        source = path / ("dataset.pt" if baseline else "model.ckpt")
        if not source.is_file():
            raise ValueError(f"Missing dataset state or checkpoint {source.name}")
        state = torch.load(source, map_location="cpu", weights_only=False)
        params = state if baseline else state.get("dataset_parameters")
        if not params:
            raise ValueError("Checkpoint missing fitted dataset parameters")
        calendar = meta["calendar"]
        schema = meta["schema"]
        targets = meta["target_cols"]
        if (set(schema) != set(_SCHEMA_FIELDS)
                or params["group_ids"] != meta["group_ids"]
                or params["target"] != (targets[0] if len(targets) == 1 else targets)
                or any(params[k] != v for k, v in schema.items())):
            raise ValueError("Incompatible dataset configuration")
        options = state.get("tm_options", {}) if not baseline else {}
        features = meta["group_features"]
        if not set(features).issubset(meta["group_ids"]) or not set(features.values()).issubset(
            params["static_categoricals"]
        ):
            raise ValueError("Incompatible group feature mapping")
        original = {v:k for k,v in features.items()}
        schema["static_categoricals"] = [original.get(c, c) for c in schema["static_categoricals"]]
        obj = cls(time_col=meta["time_col"], freq=calendar["freq"], group_ids=meta["group_ids"],
                  target_cols=targets, model=name, batch_size=meta["batch_size"],
                  max_epochs=meta["max_epochs"], n_samples=meta["n_samples"],
                  trainer_kwargs=meta["trainer_kwargs"], **schema, **options)
        validate_model(name, params, **obj.options)
        obj.pipeline.calendar = Calendar(calendar["time_idx_origin_date"], calendar["freq"])
        if obj.pipeline.calendar.metadata != calendar:
            raise ValueError("Incompatible calendar metadata")
        obj.pipeline.group_features = meta["group_features"]
        obj.pipeline.fitted = params
        obj.first_val_idx = meta["first_val_idx"]
        obj._checkpoint = source.resolve()
        obj.model = (Baseline() if baseline else model_class.load_from_checkpoint(
            source, map_location="cpu", strict=True)).eval()
        return obj
