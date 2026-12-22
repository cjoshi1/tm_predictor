"""Single-origin input preparation, keyed forecasts and scoring."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from pytorch_forecasting.metrics import MultiLoss, QuantileLoss

from .data.preprocessors import index_frame
from .data.split import Coverage


def components(value):
    return list(value) if isinstance(value, (tuple, list)) else [value]


def prepare_request(pipeline, frame, *, prediction):
    params = pipeline.fitted
    horizon = params["max_prediction_length"]
    data, grid = index_frame(frame, pipeline.time_col, pipeline.groups,
                             pipeline.freq, pipeline.calendar)
    for role in ("time_varying_known_reals", "time_varying_known_categoricals",
                 "time_varying_unknown_reals", "time_varying_unknown_categoricals",
                 "static_reals", "static_categoricals"):
        for field in params.get(role) or ():
            if field not in pipeline.group_features.values() and field not in data:
                raise ValueError(f"Missing required field {field}")

    for field in params.get("time_varying_known_reals") or []:
        if (not pd.api.types.is_numeric_dtype(data[field]) or data[field].isna().any()
                or not np.isfinite(data[field]).all()):
            raise ValueError(f"{field} requires finite numerical values")
    normalizer = params["target_normalizer"]
    norms = getattr(normalizer, "normalizers", [normalizer])
    unknowns = [*params["time_varying_unknown_reals"],
                *(params.get("time_varying_unknown_categoricals") or [])]
    for key, rows in data.groupby(pipeline.groups, observed=True, sort=False):
        end = int(rows.time_idx.max())
        origin = end - horizon
        historical = rows[rows.time_idx <= origin]
        future = rows[rows.time_idx > origin]
        if prediction:
            missing = sorted(set(range(origin + 1, end + 1)) - set(future.time_idx))
            if missing:
                dates = [grid.date(i).isoformat() for i in missing]
                raise ValueError(f"{key} missing forecast dates {dates}")
        for target, norm in zip(pipeline.targets, norms):
            values = rows[target]
            required = historical[target] if prediction else values
            if (required.isna().any() or not pd.api.types.is_numeric_dtype(values)
                    or not np.isfinite(values.dropna()).all()):
                raise ValueError(f"{key} invalid or missing {target}")
            transform = norm.transformation
            if isinstance(transform, str):
                invalid = {
                    "log": values <= 0, "log1p": values <= -1,
                    "logit": (values <= 0) | (values >= 1),
                    "sqrt": values < 0, "softplus": values < 0, "relu": values < 0,
                }.get(transform)
                if invalid is not None and invalid.any():
                    raise ValueError(f"{key} invalid {target} for {transform}")
        if prediction and not historical.empty:
            for field in unknowns:
                absent = future.index[future[field].isna()]
                if len(absent):
                    previous = historical[field].dropna()
                    if not previous.empty:
                        data.loc[absent, field] = previous.iloc[-1]
    return data


def _levels(levels):
    values = list(levels)
    if len(set(values)) != len(values) or any(not 0 < q < 1 for q in values):
        raise ValueError("Quantiles must be unique and between zero and one")
    return values


def extract_points(raw, levels=None):
    """PF already returns business units, including for rescaled quantile heads."""
    if levels is not None:
        if 0.5 not in levels:
            raise ValueError("Point forecasts require quantile 0.5")
        if raw.ndim != 3 or raw.size(-1) != len(levels):
            raise RuntimeError("Unexpected quantile dimensions")
        return raw[..., levels.index(0.5)]
    return raw.squeeze(-1) if raw.ndim == 3 and raw.size(-1) == 1 else raw


@torch.inference_mode()
def infer(model, dataset, *, model_id, batch_size, n_samples, quantiles):
    loader = dataset.to_dataloader(train=False, batch_size=batch_size, num_workers=0)
    model.eval()
    if model_id == "deepar":
        requested = [0.1, 0.5, 0.9] if quantiles is True else list(quantiles or [])
        levels = _levels(requested)
        if 0.5 not in levels:
            levels.append(0.5)
        result = model.predict(
            loader, mode="quantiles", mode_kwargs={"quantiles": levels},
            n_samples=n_samples, return_index=True,
            trainer_kwargs=dict(logger=False, enable_progress_bar=False,
                                accelerator="cpu", devices=1),
        )
        return result.index, components(result.output), [levels]*len(dataset.target_names), requested

    losses = model.loss.metrics if isinstance(model.loss, MultiLoss) else [model.loss]
    levels = [list(m.quantiles) if isinstance(m, QuantileLoss) else None for m in losses]
    if model_id == "baseline":
        levels = [None]*len(dataset.target_names)
    requested = []
    if quantiles:
        if not all(levels):
            raise ValueError("Point heads do not provide quantiles")
        requested = _levels(levels[0] if quantiles is True else quantiles)
        if any(not set(requested).issubset(q) for q in levels):
            raise ValueError("Requested quantiles must be configured for every target")
    indices, outputs = [], [[] for _ in dataset.target_names]
    for x, _ in loader:
        indices.append(dataset.x_to_index(x))
        try:
            output = model(x)
        except RuntimeError as error:
            # oneDNN can reject single-series LSTM descriptors on Apple Silicon.
            if str(error) != "could not create a primitive" or not torch.backends.mkldnn.enabled:
                raise
            with torch.backends.mkldnn.flags(enabled=False):
                output = model(x)
        raw = components(output["prediction"])
        for batches, values in zip(outputs, raw, strict=True):
            batches.append(values.cpu())
    return pd.concat(indices, ignore_index=True), [torch.cat(b) for b in outputs], levels, requested


def forecasts(pipeline, partition, result):
    index, outputs, levels, requested = result
    groups, targets = pipeline.groups, pipeline.targets
    grid = pipeline.calendar
    horizon = pipeline.fitted["max_prediction_length"]
    expected = {(w["group"], w["forecast_origin"]) for w in partition.report.windows}
    keys = [(tuple(row[:-1]), grid.date(row[-1]-1))
            for row in index[[*groups, "time_idx"]].itertuples(index=False, name=None)]
    if (len(keys) != len(expected) or set(keys) != expected
            or len(expected) != len(partition.report.windows)):
        raise RuntimeError("Missing, duplicate or unexpected forecast windows")
    rows = []
    for target, raw, qs in zip(targets, outputs, levels, strict=True):
        points = extract_points(raw, qs)
        if points.shape != (len(keys), horizon) or not torch.isfinite(raw).all():
            raise RuntimeError(f"Invalid or missing predictions for {target}")
        for i, (key, origin) in enumerate(keys):
            for step in range(1, horizon+1):
                row = dict(zip(groups, key))
                row[pipeline.time_col] = grid.date(index["time_idx"].iat[i] + step - 1)
                row.update(forecast_origin=origin, horizon=step, target_kpi=target,
                           prediction=points[i, step-1].item())
                for q in requested:
                    row[f"q_{q}"] = raw[i, step-1, qs.index(q)].item()
                rows.append(row)
    return pd.DataFrame(rows)


def actuals(pipeline, dataset, batch_size):
    """Read actual PF decoder labels, including any internal gap fills."""
    rows = []
    for x, (labels, _) in dataset.to_dataloader(train=False, batch_size=batch_size, num_workers=0):
        keys = dataset.x_to_index(x)
        for target, values in zip(pipeline.targets, components(labels), strict=True):
            for i, key in enumerate(keys.to_dict("records")):
                start = key.pop("time_idx")
                for h, label in enumerate(values[i].tolist(), 1):
                    rows.append({**key, pipeline.time_col: pipeline.calendar.date(start+h-1),
                                 "forecast_origin": pipeline.calendar.date(start-1),
                                 "target_kpi": target, "horizon": h, "actual": label})
    return pd.DataFrame(rows)


def scores(frame):
    error = frame.prediction - frame.actual
    denominator = frame.prediction.abs() + frame.actual.abs()
    values = frame.assign(MAE=error.abs(), MSE=error**2,
                          SMAPE=2*error.abs()/denominator.replace(0, 1))
    metrics = ["MAE", "MSE", "SMAPE"]
    by_horizon = values.groupby(["target_kpi", "horizon"], sort=False)
    detail = by_horizon[metrics].mean()
    detail["count"] = by_horizon.size()
    by_target = detail.groupby(level="target_kpi", sort=False)
    summary = by_target[metrics].mean()
    summary["count"] = by_target["count"].sum()
    for table in (detail, summary):
        table["RMSE"] = np.sqrt(table.pop("MSE"))
    return detail.reset_index(), summary.reset_index()


@dataclass
class Evaluation:
    by_horizon: pd.DataFrame
    summary: pd.DataFrame
    forecasts: pd.DataFrame
    report: Coverage
