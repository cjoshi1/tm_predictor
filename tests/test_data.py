"""Calendar, input contracts and PF integration for Gate 4."""

import pickle

import numpy as np
import pandas as pd
import pytest
import torch

from tm_predictor.data import GroupNormalizer, MultiNormalizer, NaNLabelEncoder, TorchNormalizer

from tm_predictor.data.preprocessors import Calendar, index_frame, prepare_columns


def indexed(frame):
    return index_frame(frame, "date", ["store"], "D")[0]


def test_data1_shared():
    frame = pd.DataFrame(dict(store=list("ABAB"), date=pd.to_datetime(
        ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-03"])))
    result = indexed(frame.sample(frac=1, random_state=42))
    assert result.store.tolist() == list("AABB")
    assert result.time_idx.tolist() == [0, 2, 1, 2]


@pytest.mark.parametrize("freq", ["min", "15min", "h", "6h", "D", "2D", "W-MON",
                                  "MS", "QS", "QS-FEB", "YS", "YS-JUL"])
def test_data2_6_roundtrip(freq):
    dates = pd.date_range("2024-02-28 23:59" if freq == "min" else "2024-02-28",
                          periods=5, freq=freq)
    if freq in ("MS", "QS", "QS-FEB", "YS", "YS-JUL"):
        dates = pd.date_range("2023-12-01", periods=6, freq=freq)
    meta = Calendar(dates[0], freq).metadata
    grid = Calendar(meta["time_idx_origin_date"], meta["freq"])
    assert [grid.index(dates[i]) for i in (0, 1, 3)] == [0, 1, 3]
    assert [grid.date(grid.index(d)) for d in dates] == list(dates)


@pytest.mark.parametrize("freq", [None, "0D", "W", "W-XYZ", "2W-MON", "ME", "B", "2MS"])
def test_data3_frequency(freq):
    with pytest.raises(ValueError):
        Calendar("2024-01-01", freq)


@pytest.mark.parametrize("freq,bad", [("MS", "2024-02-02"), ("W-MON", "2024-01-02"),
    ("h", "2024-01-01 01:01"), ("min", "2024-01-01 00:00:00.001")])
def test_data3_alignment(freq, bad):
    with pytest.raises(ValueError):
        Calendar(bad, freq)
    with pytest.raises(ValueError):
        Calendar("2024-01-01", freq).index(bad)


def test_data3_multiplier():
    with pytest.raises(ValueError):
        Calendar("2024-01-01", "2D").index("2024-01-02")


def test_data4_duplicate():
    frame = pd.DataFrame(dict(store=["a", "b"], date=["2024-01-01", "2024-01-01 00:00"]))
    assert len(indexed(frame)) == 2
    with pytest.raises(ValueError, match="Duplicate"):
        indexed(frame.assign(store="a"))


@pytest.mark.parametrize("bad", [None, pd.NaT, "2024-01-01T00:00:00Z"])
def test_data5_timestamps(bad):
    with pytest.raises(ValueError):
        indexed(pd.DataFrame(dict(store=["a"], date=[bad])))


def test_data7_history():
    frame = pd.DataFrame(dict(store=list("abab"), date=["2024-01-01"]*2 + ["2024-01-02"]*2,
                              x=[2, 3, np.nan, np.nan], y=1, price=4))
    params = dict(group_ids=["store"], target="y", time_varying_unknown_reals=["x", "y"],
                  time_varying_known_reals=["price"])
    result = indexed(frame.sample(frac=1, random_state=42))
    prepare_columns(result, params, {})
    assert result.y.dtype == np.float64
    assert result.x.tolist() == [2, 2, 3, 3]
    for field, row, value in [("x", 1, np.nan), ("x", 2, np.inf),
                              ("y", 2, np.nan), ("price", 3, np.nan)]:
        invalid = frame.astype({"y": float, "price": float})
        invalid.loc[row, field] = value
        with pytest.raises(ValueError, match=field):
            prepare_columns(indexed(invalid), params, {})


@pytest.mark.parametrize("explicit", [[], ["sales"], ["sales", "sales"]])
def test_data8_targets(pipeline, explicit):
    p = pipeline(target_cols=["sales", "cost"], time_varying_unknown_reals=explicit)
    assert p.params["time_varying_unknown_reals"] == ["sales", "cost"]
    for role in ("time_varying_known_reals", "time_varying_known_categoricals"):
        with pytest.raises(ValueError, match=role):
            pipeline(**{role: ["sales"]})


def test_data9_normalizers(pipeline, series):
    targets = ["sales", "cost"]
    for norm in ("auto", MultiNormalizer([GroupNormalizer(groups=["store"]), TorchNormalizer()])):
        ds = pipeline(target_cols=targets, target_normalizer=norm).fit(
            series(), val_split_fraction=.3).training.dataset
        assert isinstance(ds.target_normalizer, MultiNormalizer)
        assert ds.target_names == targets
        assert len(ds.target_normalizer.normalizers) == 2
        assert all(isinstance(n, TorchNormalizer) for n in ds.target_normalizer.normalizers)
        if norm != "auto":
            assert type(ds.target_normalizer[1]) is TorchNormalizer
    for bad in [NaNLabelEncoder(), GroupNormalizer(), MultiNormalizer([TorchNormalizer()]),
                MultiNormalizer([TorchNormalizer(), NaNLabelEncoder()])]:
        with pytest.raises(ValueError):
            pipeline(target_cols=targets, target_normalizer=bad)


@pytest.mark.parametrize("field,values", [("category", [1, "1"]), ("category", ["nan", "other"]),
                                           ("store", [None, "a"])])
def test_data10_invalid(pipeline, series, field, values):
    df = series()
    df[field] = df[field].astype(object)
    df.loc[:1, field] = values
    p = pipeline(time_varying_known_categoricals=["category"])
    with pytest.raises(ValueError, match=field):
        p.fit(df, val_split_fraction=.3)
    p.fit(series(), val_split_fraction=.3)
    with pytest.raises(ValueError, match=field):
        pickle.loads(pickle.dumps(p)).transform(df)


def test_data10_categories(pipeline, series):
    df = series()
    df["category"] = ["known", None, np.nan, pd.NA] + ["known"]*15 + ["new"]
    p = pipeline(time_varying_known_categoricals=["category"])
    split = p.fit(df, val_split_fraction=.3)
    vocab = p.fitted["categorical_encoders"]["category"].classes_.copy()
    assert vocab == {"nan": 0, "known": 1}
    assert split.training.dataset.data["categoricals"][:4, 0].tolist() == [1, 0, 0, 0]
    assert split.validation.dataset.data["categoricals"][-1, 0] == 0
    restored = pickle.loads(pickle.dumps(p))
    ds = restored.transform(df).dataset
    assert ds.data["categoricals"][:, 0].tolist() == [1,0,0,0]+[1]*15+[0]
    assert ds.get_parameters()["categorical_encoders"]["category"].classes_ == vocab


@pytest.mark.parametrize("embed", [False, True])
def test_data11_identity(pipeline, series, embed):
    frame = pd.concat([series(), series("b", shift=100)], ignore_index=True)
    frame["__embedding_store"] = "conflict"
    p = pipeline(static_categoricals=["store", "store"] if embed else [],
                 target_normalizer=GroupNormalizer(groups=["store"]))
    train = p.fit(frame, val_split_fraction=.3).training.dataset
    assert p.group_features == ({"store": "__embedding_store_"} if embed else {})
    assert train.static_categoricals == list(p.group_features.values())
    enc = p.fitted["categorical_encoders"]
    assert enc["store"].classes_ == enc["__group_id__store"].classes_ == {"a": 0, "b": 1}
    assert train.target_normalizer.norm_["center"].tolist() == [7.5, 107.5]
    new = pd.concat([series(k) for k in ("d", "a", "c", "b")], ignore_index=True)
    ds = p.transform(new, stage="evaluation").dataset
    x, _ = next(iter(ds.to_dataloader(train=False, batch_size=8)))
    assert x["groups"][:, 0].tolist() == [0, 1, 2, 3]
    assert x["target_scale"][:, 0].tolist() == [7.5, 107.5, 57.5, 57.5]
    assert torch.isfinite(x["target_scale"]).all()
    if embed:
        assert x["encoder_cat"][:, 0, 0].tolist() == [1, 2, 0, 0]
    assert enc["store"].classes_ == enc["__group_id__store"].classes_ == {"a": 0, "b": 1}


@pytest.mark.parametrize("multi", [True, False])
@pytest.mark.parametrize("auto", [True, False])
def test_data12_integer(pipeline, series, multi, auto):
    targets = ["sales", "cost"] if multi else ["sales"]
    norm = MultiNormalizer([GroupNormalizer(), GroupNormalizer()]) if multi else GroupNormalizer()
    p = pipeline(target_cols=targets, target_normalizer="auto" if auto else norm,
                 static_categoricals=["store"])
    df = series()
    left = p.fit(df, val_split_fraction=.3).training.dataset
    right = p.fit(df.astype({"sales": float}), val_split_fraction=.3).training.dataset
    assert df.sales.dtype.kind == "i"
    for key in ("groups", "categoricals", "reals"):
        torch.testing.assert_close(left.data[key], right.data[key])
    for a, b in zip(left.data["target"], right.data["target"]):
        torch.testing.assert_close(a, b)
        assert a.dtype == torch.float32
    assert left.target_normalizers[0].__class__ is GroupNormalizer


@pytest.mark.parametrize("stage,day", [("training", 8), ("validation", 17)])
def test_data13_fills(pipeline, series, stage, day):
    df = series().drop(day-1)
    part = getattr(pipeline(target_cols=["sales", "cost"]).fit(
        df, val_split_date="2024-01-15"), stage)
    report = part.report
    assert report.summary["unique_fills"] == 2
    assert report.summary["occurrences"] == len(report.fills) > 2
    assert report.summary["percentage"] == pytest.approx(100*len(report.fills)/report.labels)
    seen = 0
    for i, window in enumerate(report.windows):
        x, (targets, weight) = part.dataset[i]
        assert weight is None
        for record in report.fills:
            if record["forecast_origin"] == window["forecast_origin"]:
                assert record["group"] == ("a",) and record["stage"] == stage
                assert record["timestamp"] == pd.Timestamp(2024, 1, day)
                assert record["method"] == "forward_fill"
                k = part.dataset.target_names.index(record["kpi"])
                assert targets[k][record["horizon"]-1] == record["label"] == (day-1)/(k+1)
                seen += 1
    assert seen == len(report.fills)
    x, (actual, weights) = next(iter(part.dataset.to_dataloader(train=False, batch_size=64)))
    assert weights is None
    from tm_predictor.losses import MAE
    # A unit error only at the filled positions contributes once per occurrence.
    mask = x["decoder_time_idx"] == day - 1
    for target in actual:
        assert MAE()(target + mask.float(), target).item() == pytest.approx(
            report.summary["percentage"] / 100)


def test_data14_lags(pipeline, series):
    p = pipeline(lags={"sales": [2,3,4], "price": [1]}, time_varying_known_reals=["price"])
    ds = p.fit(series(end=32).drop(6), val_split_fraction=.25).training.dataset
    price = ds.reals.index("price_lagged_by_1")
    price_scale = ds.get_parameters()["scalers"]["price"]
    assert price_scale.mean_[0] == pytest.approx(series(end=24).drop(6).price.mean())
    assert price_scale.inverse_transform([[ds.data["reals"][2, price].item()]])[0,0] == pytest.approx(12)
    assert "sales_lagged_by_2" in ds._time_varying_unknown_reals
    assert {"sales_lagged_by_3", "sales_lagged_by_4", "price_lagged_by_1"} <= set(ds._time_varying_known_reals)
    col = ds.reals.index("sales_lagged_by_3")
    row = (ds.data["time"] == 7).nonzero().item()
    scaled = ds.data["reals"][row, col]
    norm = ds.target_normalizer
    assert (scaled * norm.norm_["scale"] + norm.norm_["center"]).item() == pytest.approx(4)


def test_data11_new_combination(pipeline, series):
    groups = ["region", "store"]
    frame = pd.concat([series("a").assign(region="east"),
                       series("b", shift=100).assign(region="west")])
    p = pipeline(group_ids=groups, static_categoricals=groups,
                 target_normalizer=GroupNormalizer(groups=groups))
    p.fit(frame, val_split_fraction=.3)
    request = series("b").assign(region="east")
    part = p.transform(request, stage="evaluation")
    x, _ = next(iter(part.dataset.to_dataloader(train=False)))
    assert x["groups"].tolist() == [[0, 1]]
    assert x["encoder_cat"][0,0].tolist() == [1, 2]
    assert x["target_scale"][0,0] == 57.5


def test_data11_validation_only_groups(pipeline, series):
    df = pd.concat([series(end=30), series("b", 15, 30), series("c", 15, 30)])
    p = pipeline(static_categoricals=["store"], target_normalizer=GroupNormalizer(groups=["store"]))
    split = p.fit(df, val_split_date="2024-01-15")
    assert set(split.validation.report.counts) == {("a",), ("b",), ("c",)}
    assert p.fitted["categorical_encoders"]["store"].classes_ == {"a": 0}
    enc = split.validation.dataset.get_parameters()["categorical_encoders"]
    assert enc["store"].classes_ == enc["__group_id__store"].classes_ == {"a":0,"b":1,"c":2}
    assert enc[p.group_features["store"]].classes_ == {"nan":0,"a":1}


@pytest.mark.parametrize("settings", [
    dict(time_varying_known_reals=["price"], time_varying_unknown_reals=["price"]),
    dict(predict_mode=True), dict(min_prediction_idx=4), dict(randomize_length=True),
    dict(constant_fill_strategy={"sales":0}), dict(allow_missing_timesteps=False),
])
def test_data7_conflicting_settings(pipeline, settings):
    with pytest.raises(ValueError):
        pipeline(**settings)


def test_data9_ordered_override(pipeline, series):
    p = pipeline(target_cols=["sales","cost"],
                 target_normalizer=[TorchNormalizer(), GroupNormalizer(groups=["store"])])
    norm = p.fit(series(), val_split_fraction=.3).training.dataset.target_normalizer
    assert type(norm[0]) is TorchNormalizer and isinstance(norm[1], GroupNormalizer)


def test_data10_encoder_override(pipeline, series):
    with pytest.raises(ValueError, match="category"):
        pipeline(static_categoricals=["category"],
                 categorical_encoders={"category": NaNLabelEncoder(add_nan=False)}).fit(
                     series(), val_split_fraction=.3)
