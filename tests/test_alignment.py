"""T-EVAL-7, T-INF-2 and T-E2E-3. Actuals and forecasts paired by key against the source frame."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from tm_predictor.losses import MAE, MultiLoss
from tm_predictor.models import BaseModel, get_capabilities, register_model

SERIES, H = 23, 3
KEYS = ["store", "date", "forecast_origin", "horizon", "target_kpi"]


class Echo(BaseModel):
    """Return one scaled decoder input as the forecast. Nothing is learned."""

    def __init__(self, column=0, **kwargs):
        kwargs.setdefault("loss", MAE())
        self.save_hyperparameters()
        super().__init__(**kwargs)
        self.zero = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        raw = x["decoder_cont"][..., self.hparams.column] + 0 * self.zero
        return self.to_network_output(prediction=raw.unsqueeze(-1))


@pytest.fixture
def echo_model(monkeypatch):
    from tm_predictor.models import registry
    monkeypatch.setattr(registry, "_registry", registry._registry.copy())
    caps = replace(get_capabilities(), supports_multiple_targets=False, supports_lags=False,
                   requires_constant_encoder_length=True)
    register_model("echo", capabilities=caps)(Echo)
    return Echo


@pytest.fixture
def frames(series):
    """Distinct values per series, date and KPI. Uneven endpoints and one gap at horizon 2."""
    parts = []
    for g in range(SERIES):
        end = 24 + g % 7
        part = series(f"s{g:02d}", end-13, end, shift=g*1000)
        part["price"] = g*100. + part.date.dt.day
        parts.append(part)
    full = pd.concat(parts, ignore_index=True)
    gap_day = full[full.store == "s03"].date.max() - pd.Timedelta(days=1)
    request = full[~((full.store == "s03") & (full.date == gap_day))]
    return full, request.sample(frac=1, random_state=3)


def source(request, columns):
    """Daily source values per series with internal gaps forward filled, in long format."""
    parts = []
    for store, rows in request.groupby("store"):
        daily = rows.set_index("date")[columns].sort_index().asfreq("D").ffill()
        parts.append(daily.reset_index().assign(store=store))
    return pd.concat(parts, ignore_index=True).melt(
        id_vars=["store", "date"], value_vars=columns, var_name="target_kpi", value_name="source")


def check_keys(got, request, targets):
    assert len(got) == request.store.nunique() * H * len(targets) and not got.duplicated(KEYS).any()
    expected = pd.MultiIndex.from_product(
        [request.store.unique(), range(1, H + 1), targets], names=["store", "horizon", "target_kpi"])
    observed = pd.MultiIndex.from_frame(got[list(expected.names)])
    pd.testing.assert_index_equal(observed.sort_values(), expected.sort_values())
    origin = got.store.map(request.groupby("store").date.max()) - pd.Timedelta(days=H)
    assert (got.forecast_origin == origin).all()
    assert (got.date == got.forecast_origin + pd.to_timedelta(got.horizon, unit="D")).all()


@pytest.mark.parametrize("model,targets", [("baseline", ["sales", "cost"]), ("tft", ["sales", "cost"]),
                                            ("deepar", ["sales"]), ("echo", ["sales"])])
def test_eval7_actuals(predictor, frames, echo_model, model, targets):
    """T-EVAL-7 and T-E2E-3. Every actual equals its own source cell across several batches."""
    full, request = frames
    options = dict(target_cols=targets, batch_size=4)
    if model == "tft":
        options["loss"] = MultiLoss([MAE(), MAE()])
    if model == "echo":
        options["time_varying_known_reals"] = ["price"]
    p = predictor(model, **options).fit(full, val_split_fraction=.3)
    torch.manual_seed(77)
    result = p.evaluate(request)
    got = result.forecasts
    check_keys(got, request, targets)
    truth = source(request, targets)
    check = got.merge(truth, on=["store", "date", "target_kpi"], how="left", validate="one_to_one")
    assert (check.actual == check.source).all()
    assert {(f["group"], f["kpi"], f["horizon"]) for f in result.report.fills} == {
        (("s03",), kpi, 2) for kpi in targets}
    assert (result.by_horizon["count"] == SERIES).all()
    error = check.prediction - check.source
    expected_cells = {(target, h) for target in targets for h in range(1, H + 1)}
    assert set(zip(result.by_horizon.target_kpi, result.by_horizon.horizon)) == expected_cells
    assert len(result.by_horizon) == len(expected_cells)
    for row in result.by_horizon.itertuples(index=False):
        cell = (check.target_kpi == row.target_kpi) & (check.horizon == row.horizon)
        assert row.MAE == pytest.approx(error[cell].abs().mean())
        assert row.RMSE == pytest.approx(np.sqrt((error[cell]**2).mean()))
        magnitude = check.prediction[cell].abs() + check.source[cell].abs()
        assert row.SMAPE == pytest.approx((2 * error[cell].abs() / magnitude).mean())
    if model == "baseline":
        last = truth.rename(columns={"date": "forecast_origin", "source": "last"})
        check = check.merge(last, on=["store", "forecast_origin", "target_kpi"], validate="many_to_one")
        assert (check.prediction == check["last"]).all()


def test_eval7_forecast_dates(predictor, frames, echo_model):
    """T-EVAL-7. A forecast that echoes a known input lands on that input's series and date."""
    full, request = frames
    p = predictor("echo", time_varying_known_reals=["price"], batch_size=4)
    p.fit(full, val_split_fraction=.3)
    assert p.pipeline.transform(request, stage="evaluation").dataset.reals.index("price") == 0
    scaler = p.pipeline.fitted["scalers"]["price"]
    # Prediction needs every forecast date, so it runs without the gapped series.
    complete = request[request.store != "s03"]
    for got, request in ((p.evaluate(request).forecasts, request), (p.predict(complete), complete)):
        check_keys(got, request, ["sales"])
        got = got.assign(price=scaler.inverse_transform(got[["prediction"]].to_numpy())[:, 0])
        truth = source(request, ["price"])
        check = got.merge(truth, on=["store", "date"], how="left", validate="one_to_one")
        assert check.price.to_numpy() == pytest.approx(check.source.to_numpy(), abs=1e-2)


def test_inf2_keyed(predictor, frames):
    """T-INF-2. Placeholder and actual futures give the same forecast for each key."""
    full, request = frames
    p = predictor("tft", batch_size=4).fit(full, val_split_fraction=.3)
    blank = request.astype({"sales": float})
    future = blank.date > blank.store.map(blank.groupby("store").date.max()) - pd.Timedelta(days=H)
    blank.loc[future, "sales"] = float("nan")
    # Prediction needs every forecast date, so compare the series without the gap.
    blank = blank[blank.store != "s03"]
    predicted = p.predict(blank).sort_values(KEYS, ignore_index=True)
    evaluated = p.evaluate(request).forecasts
    evaluated = evaluated[evaluated.store != "s03"].sort_values(KEYS, ignore_index=True)
    assert len(predicted) == (SERIES-1) * H
    pd.testing.assert_frame_equal(predicted, evaluated[list(predicted)], rtol=1e-5, atol=1e-6)
