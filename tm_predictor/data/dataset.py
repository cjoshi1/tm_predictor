"""Prepare single-frame training and rolling validation datasets."""

from copy import deepcopy
from dataclasses import dataclass

from sklearn.preprocessing import StandardScaler

from tm_predictor.models import validate_model
from . import (EncoderNormalizer, GroupNormalizer, MultiNormalizer, NaNLabelEncoder,
               TimeSeriesDataSet, TorchNormalizer)
from .preprocessors import index_frame, prepare_columns
from .split import Coverage, coverage, validation_start


class _LagScaler(StandardScaler):
    """PF passes source and lagged series through the same fitted scaler."""

    def transform(self, X, copy=None):
        if hasattr(X, "columns") and len(X.columns) == 1:
            source, = self.feature_names_in_
            prefix = f"{source}_lagged_by_"
            name = X.columns[0]
            if name.startswith(prefix) and name[len(prefix):].isdigit():
                X = X.rename(columns={name: source})
        return super().transform(X, copy=copy)


@dataclass
class Partition:
    dataset: TimeSeriesDataSet
    report: Coverage


@dataclass
class DataSplit:
    training: Partition
    validation: Partition | None
    first_val_idx: int | None


def _normalizers(params, targets):
    normalizer = params.get("target_normalizer", "auto")
    if normalizer is None and len(targets) > 1:
        raise ValueError("Use a MultiNormalizer for multiple targets")
    if isinstance(normalizer, (list, tuple)):
        normalizer = params["target_normalizer"] = MultiNormalizer(list(normalizer))
    if normalizer is None or normalizer == "auto":
        return []
    components = normalizer.normalizers if isinstance(normalizer, MultiNormalizer) else [normalizer]
    if (isinstance(normalizer, MultiNormalizer) != (len(targets) > 1)
            or len(components) != len(targets)):
        raise ValueError("target_normalizer must match ordered targets")
    for component in components:
        if not isinstance(component, TorchNormalizer) or isinstance(component, MultiNormalizer):
            raise ValueError("Expected continuous target_normalizer")
        if isinstance(component, GroupNormalizer) and not set(component.groups or ()) <= set(params["group_ids"]):
            raise ValueError("GroupNormalizer requires group ID fields")
        if isinstance(component, EncoderNormalizer):
            minimum = params.get("min_encoder_length") or params["max_encoder_length"]
            if minimum < component.min_length:
                raise ValueError("Insufficient history for EncoderNormalizer")
    return components


def _training_rows(frame, params, normalizers):
    groups = params["group_ids"]
    per_series = any(isinstance(n, GroupNormalizer) and n.method == "standard"
                     and set(n.groups or []) == set(groups) for n in normalizers)
    if not per_series:
        return frame, {}
    counts = frame.groupby(groups, observed=True)["time_idx"].transform("size")
    short = counts < 2
    excluded = {key: dict(observations=1, minimum=2, reason="per-series standard normalization")
                for key in frame.loc[short, groups].itertuples(index=False, name=None)}
    return frame.loc[~short].copy(), excluded


def _partition(stage, frame, params, calendar, *, boundary=None, eligible_rows=None, excluded=None):
    """Let PF decide eligibility. Translate only its empty-index condition."""
    data = frame if eligible_rows is None else eligible_rows
    dataset = None
    lag = max((k for values in (params.get("lags") or {}).values() for k in values), default=0)
    visible = data
    if boundary is not None:
        visible = data[data.time_idx >= boundary - params["max_encoder_length"] - lag]
    if not visible.empty and visible.groupby(params["group_ids"], observed=True).size().max() > lag:
        try:
            if stage == "training":
                dataset = TimeSeriesDataSet(data, **params)
            else:
                local = dict(params, categorical_encoders=params["categorical_encoders"].copy())
                # PF extends its internal identity encoder automatically. Keep the
                # ordinary group column used by GroupNormalizer on identical codes.
                encoders = local["categorical_encoders"]
                for key in params["group_ids"]:
                    identity = deepcopy(encoders[f"__group_id__{key}"])
                    encoders[key] = identity.fit(visible[key].to_numpy(), overwrite=False)
                dataset = TimeSeriesDataSet.from_parameters(
                    local, data, min_prediction_idx=boundary,
                    predict=stage in ("prediction", "evaluation"), stop_randomization=True,
                )
        except AssertionError as error:
            if not str(error).startswith("filters should not remove entries all entries"):
                raise
    report = coverage(stage, frame, dataset, params, calendar, excluded or {}, boundary)
    return Partition(dataset, report)


class DataPipeline:
    """Fit on a shared calendar split, then reuse frozen PF parameters."""

    def __init__(self, *, time_col, freq, group_ids, target_cols, max_encoder_length,
                 max_prediction_length, model="tft", loss=None, **settings):
        self.time_col = time_col
        self.freq = freq
        self.groups = [group_ids] if isinstance(group_ids, str) else list(group_ids)
        self.targets = [target_cols] if isinstance(target_cols, str) else list(target_cols)
        if not self.groups or not self.targets:
            raise ValueError("Specify group_ids and target_cols")
        if len(set(self.groups)) != len(self.groups) or set(self.groups) & set(self.targets):
            raise ValueError("Group IDs must be distinct and separate from targets")
        if set(settings.get("time_varying_known_reals") or []) & set(
            settings.get("time_varying_unknown_reals") or []
        ):
            raise ValueError("A numerical field cannot be both known and unknown")
        # Randomization and custom fills would invalidate decoded-index provenance.
        managed = dict(time_idx="time_idx", allow_missing_timesteps=True,
                       min_prediction_idx=None, predict_mode=False,
                       constant_fill_strategy=None, randomize_length=False)
        for key, expected in managed.items():
            if key in settings and settings[key] != expected:
                raise ValueError(f"{key} is managed by the data pipeline")
        for role in ("time_varying_known_reals", "time_varying_known_categoricals",
                     "static_reals", "static_categoricals", "time_varying_unknown_categoricals"):
            if set(self.targets).intersection(settings.get(role) or []):
                raise ValueError(f"Targets cannot be declared in {role}")
        unknown = list(dict.fromkeys([*(settings.get("time_varying_unknown_reals") or []),
                                      *self.targets]))
        self.params = dict(settings, time_idx="time_idx", group_ids=self.groups,
                           target=self.targets[0] if len(self.targets) == 1 else self.targets,
                           time_varying_unknown_reals=unknown, allow_missing_timesteps=True,
                           max_encoder_length=max_encoder_length,
                           max_prediction_length=max_prediction_length)
        validate_model(model, self.params, loss=loss)
        self.normalizers = _normalizers(self.params, self.targets)

    def _schema(self, frame):
        params = deepcopy(self.params)
        copies = {}
        static = list(dict.fromkeys(params.get("static_categoricals") or []))
        for key in self.groups:
            if key in static:
                name = f"__embedding_{key}"
                while name in frame or name in copies.values():
                    name += "_"
                copies[key] = name
                static[static.index(key)] = name
        params["static_categoricals"] = static
        features = static + list(params.get("time_varying_known_categoricals") or []) + list(
            params.get("time_varying_unknown_categoricals") or [])
        if set(features).intersection(self.groups):
            raise ValueError("Use static_categoricals for group embeddings")
        encoders = params.get("categorical_encoders") or {}
        for name, encoder in encoders.items():
            if (name not in features or not isinstance(encoder, NaNLabelEncoder)
                    or not encoder.add_nan or hasattr(encoder, "classes_")):
                raise ValueError(f"{name} requires an unfitted NaNLabelEncoder(add_nan=True)")
        params["categorical_encoders"] = {
            c: encoders.get(c, NaNLabelEncoder(add_nan=True)) for c in features
        }
        reals = set(params.get("time_varying_known_reals") or []) | set(params["time_varying_unknown_reals"])
        scalers = dict(params.get("scalers") or {})
        for name in (set(params.get("lags") or {}) & reals) - set(self.targets):
            scalers.setdefault(name, _LagScaler())
        params["scalers"] = scalers
        return params, copies

    def fit(self, frame, *, val_split_date=None, val_split_fraction=None):
        data, calendar = index_frame(frame, self.time_col, self.groups, self.freq)
        boundary = validation_start(calendar, 0, data.time_idx.max(),
                                    val_split_date=val_split_date,
                                    val_split_fraction=val_split_fraction)
        return self._fit_indexed(data, calendar, boundary)

    def fit_combined(self, frame):
        """Refit all preprocessing on the original training and validation rows."""
        data, calendar = index_frame(frame, self.time_col, self.groups, self.freq)
        return self._fit_indexed(data, calendar, None)

    def _fit_indexed(self, data, calendar, boundary):
        params, copies = self._schema(data)
        prepare_columns(data, params, copies)
        history = data if boundary is None else data[data.time_idx < boundary].copy()
        train, excluded = _training_rows(history, params, self.normalizers)
        training = _partition("training", history, params, calendar, eligible_rows=train, excluded=excluded)
        fitted = training.dataset.get_parameters()
        validation = None
        if boundary is not None:
            validation = _partition("validation", data, fitted, calendar, boundary=boundary)
        self.calendar, self.group_features, self.fitted = calendar, copies, deepcopy(fitted)
        return DataSplit(training, validation, boundary)

    def transform(self, frame, *, stage="validation", first_prediction_idx=None):
        """Reuse a fitted schema on prepared observations, without fitting new scales."""
        if stage not in ("validation", "evaluation", "prediction"):
            raise ValueError(f"Unsupported stage {stage}")
        data, _ = index_frame(frame, self.time_col, self.groups, self.freq, self.calendar)
        return self._transform_indexed(data, stage, first_prediction_idx)

    def _transform_indexed(self, data, stage, first_prediction_idx=None):
        eligible = data
        if stage == "prediction":
            # A full future with no historical row has no safe placeholder source.
            # Keep the group in coverage, but never pass its null targets to PF.
            groups = data.groupby(self.groups, observed=True)["time_idx"]
            span = groups.transform("max") - groups.transform("min")
            eligible = data.loc[span >= self.fitted["max_prediction_length"]].copy()
        if not eligible.empty:
            prepare_columns(eligible, self.fitted, self.group_features)
        return _partition(stage, data, self.fitted, self.calendar, boundary=first_prediction_idx,
                          eligible_rows=eligible)
