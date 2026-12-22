"""Prediction boundaries, future inputs and output integrity."""

import pandas as pd
import pytest
import torch
from tm_predictor.data import GroupNormalizer
from tm_predictor.data.split import NoEligibleWindows
from tm_predictor.inference import prepare_request
from tm_predictor.models import IncompatibleModelError


def test_inf1_placeholders(predictor, series):
    df = pd.concat([series(), series("b", shift=50)], ignore_index=True)
    p = predictor(target_cols=["sales","cost"]).fit(df, val_split_fraction=.3)
    history = df[df.date.dt.day<=17]
    future = df[df.date.dt.day>17].drop(columns=["sales","cost"])
    test = pd.concat([history, future])
    prepared = prepare_request(p.pipeline, test, prediction=True)
    for name, part in prepared.groupby("store"):
        for kpi in ["sales","cost"]:
            assert part[kpi].tolist() == history[history.store==name][kpi].tolist()+[part[kpi].iloc[-4]]*3
    p.predict(test)
    assert not p.reports["prediction"].fills
    test.loc[0,"cost"] = float("nan")
    with pytest.raises(ValueError, match="a.*cost"):
        p.predict(test)
    p = predictor(target_normalizer=GroupNormalizer(transformation="log")).fit(df, val_split_fraction=.3)
    df.loc[16,"sales"] = 0
    with pytest.raises(ValueError, match="sales.*log"):
        p.predict(df)


@pytest.mark.parametrize("model,lag", [("tft",3), ("deepar",3), ("deepar",4)])
def test_inf2_invariance(predictor, series, model, lag):
    options = dict(time_varying_unknown_reals=["price"]) if model=="tft" else {}
    df = pd.concat([series(end=30),series("b",end=30,shift=20)], ignore_index=True)
    p = predictor(model, lags={"sales":[lag]}, **options).fit(df, val_split_fraction=.3)
    state = {k:v.clone() for k,v in p.model.state_dict().items()}
    keys = ["store", "date", "forecast_origin", "horizon", "target_kpi"]
    predictions = []
    for value in [float("nan"), 999., 13.]:
        test = df.astype({"sales":float})
        test.loc[test.date.dt.day>27, ["sales","price"]] = value
        torch.manual_seed(42)
        predictions.append(p.predict(test).set_index(keys, verify_integrity=True).sort_index())
        assert p.reports["prediction"].labels == 0
        if pd.notna(value):
            torch.manual_seed(42)
            evaluation = p.evaluate(test)
            assert set(evaluation.forecasts.actual) == {value}
            assert not evaluation.report.fills
            evaluated = evaluation.forecasts.set_index(keys, verify_integrity=True).sort_index()
            pd.testing.assert_series_equal(evaluated.prediction, predictions[0].prediction,
                                           rtol=1e-5, atol=1e-6)
    for other in predictions[1:]:
        pd.testing.assert_frame_equal(predictions[0], other)
    for key, old in state.items():
        torch.testing.assert_close(p.model.state_dict()[key], old)


def test_inf3_coverage(predictor, series, caplog):
    p = predictor().fit(series(), val_split_fraction=.3)
    short = series("short",end=6)
    with caplog.at_level("INFO"):
        result = p.predict(pd.concat([short,series()]))
    assert set(result.store)=={"a"} and "short" in caplog.text
    assert ("short",) in p.reports["prediction"].excluded
    with pytest.raises(NoEligibleWindows, match="prediction"):
        p.predict(short)


def test_inf4_known(predictor, series):
    p = predictor("tft", time_varying_known_reals=["price"]).fit(series(), val_split_fraction=.3)
    df = series()
    df.loc[18,"price"] = float("nan")
    for test in (df, df.drop(columns="price")):
        with pytest.raises(ValueError, match="price"):
            p.predict(test)


def test_inf5_unknowns(predictor, series):
    with pytest.raises(IncompatibleModelError):
        predictor("deepar", time_varying_unknown_reals=["price"])
    frame = series(end=30)
    p = predictor("tft", time_varying_unknown_reals=["price"],
                  time_varying_unknown_categoricals=["category"],
                  lags={"sales":[3]}).fit(frame, val_split_fraction=.3)
    df = frame.astype({"sales":float})
    df.loc[27:, ["sales","price","category"]] = None
    prepared = prepare_request(p.pipeline, df, prediction=True)
    assert prepared.price.tolist()[-3:] == [54.]*3
    assert prepared.category.tolist()[-3:] == ["known"]*3
    ds = p.pipeline.transform(prepared, stage="prediction").dataset
    x, _ = next(iter(ds.to_dataloader(train=False)))
    col = ds.reals.index("sales_lagged_by_3")
    center, scale = x["target_scale"][0]
    torch.testing.assert_close(x["decoder_cont"][0,:,col]*scale+center, torch.tensor([25.,26.,27.]))
    a = p.predict(df)
    df.loc[27:, ["price","category"]] = [1000., "unseen"]
    pd.testing.assert_frame_equal(a, p.predict(df))


@pytest.mark.parametrize("duplicate", [True,False])
def test_inf6_keys(predictor, series, monkeypatch, duplicate):
    from tm_predictor import predictor as api
    p = predictor(target_cols=["sales","cost"]).fit(series(), val_split_fraction=.3)
    frame = pd.concat([series(),series("b",end=17)])
    points = p.predict(frame)
    for group, origin in [("a",17),("b",14)]:
        rows = points[points.store==group]
        assert len(rows)==6 and not rows.duplicated(["date","target_kpi"]).any()
        assert set(rows.forecast_origin.dt.day)=={origin}
        assert (rows.date.dt.day == rows.horizon+origin).all()
    original = api.infer
    def corrupt(*args, **kwargs):
        index, *rest = original(*args, **kwargs)
        return (index.iloc[[0,0] if duplicate else [0]], *rest)
    monkeypatch.setattr(api, "infer", corrupt)
    with pytest.raises(RuntimeError, match="forecast windows"):
        p.predict(frame)


@pytest.mark.parametrize("lag", [0,3])
def test_inf7_threshold(predictor, series, lag):
    p = predictor("tft", max_encoder_length=5, lags={"sales":[lag]} if lag else None)
    p.fit(series(end=30), val_split_fraction=.3)
    assert len(p.predict(series(end=8+lag)))==3
    with pytest.raises(NoEligibleWindows):
        p.predict(series(end=7+lag))


def test_inf8_gap(predictor, series):
    p = predictor(max_encoder_length=3, max_prediction_length=2).fit(series(), val_split_fraction=.3)
    df = series(end=5).astype({"sales":float})
    df.loc[3:,"sales"] = float("nan")
    with pytest.raises(ValueError, match="a.*2024-01-04"):
        p.predict(df.drop(3))
    points = p.predict(df)
    assert points.prediction.tolist()==[3,3] and points.date.dt.day.tolist()==[4,5]


@pytest.mark.parametrize("model", ["tft","deepar"])
@pytest.mark.parametrize("lag", [0,7])
def test_inf9_variable(predictor, series, tmp_path, model, lag):
    p = predictor(model, min_encoder_length=7,max_encoder_length=30,
                  min_prediction_length=3,max_prediction_length=7,
                  lags={"sales":[lag]} if lag else None)
    p.fit(series(end=85),val_split_fraction=.25)
    df = pd.concat([series(str(n),end=n+7) for n in [6,7,15,30]])
    for current in [p, p.load_checkpoint(p.save_checkpoint(tmp_path))]:
        for points in [current.predict(df), current.evaluate(df).forecasts]:
            expected = {"15","30"} if lag else {"7","15","30"}
            assert set(points.store)==expected
            assert (points.groupby("store").size()==7).all()
        assert ("6",) in current.reports["prediction"].excluded
        assert current.pipeline.fitted["min_prediction_length"]==3


def test_inf3_future_only(predictor, series):
    p = predictor().fit(series(), val_split_fraction=.3)
    cold = series("cold",end=3).assign(sales=float("nan"))
    assert set(p.predict(pd.concat([series(),cold])).store)=={"a"}
    assert ("cold",) in p.reports["prediction"].excluded
    with pytest.raises(NoEligibleWindows):
        p.predict(cold)


def test_inf1_negative_relu(predictor,series):
    p = predictor(target_normalizer=GroupNormalizer(transformation="relu"))
    p.fit(series(),val_split_fraction=.3)
    df = series()
    df.loc[16,"sales"] = -1
    with pytest.raises(ValueError, match="sales.*relu"):
        p.predict(df)
