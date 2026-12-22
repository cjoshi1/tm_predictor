"""Rolling windows, leakage and coverage."""

import pandas as pd
import pytest
import torch

from tm_predictor.data import EncoderNormalizer, GroupNormalizer, MultiNormalizer
from tm_predictor.data.split import NoEligibleWindows

from tm_predictor.data.preprocessors import Calendar
from tm_predictor.data.split import validation_start


@pytest.mark.parametrize("first", [0, 37])
@pytest.mark.parametrize("n,f,offset", [(10,.7,3), (10,.2,8), (11,.2,9), (100,.29,71), (365,.2,292)])
def test_split6_fraction(first, n, f, offset):
    grid = Calendar("2024-01-01", "D")
    assert validation_start(grid, first, first+n-1, val_split_fraction=f) == first+offset
    assert validation_start(grid, first, first+n-1, val_split_date=grid.date(first+offset)) == first+offset


@pytest.mark.parametrize("bad", [None, 0, 1, -.1, 1.1, float("inf"), float("nan"), .2])
def test_split6_invalid(bad):
    grid = Calendar("2024-01-01", "D")
    with pytest.raises(ValueError):
        validation_start(grid, 0, 3, val_split_fraction=bad)


@pytest.mark.parametrize("date", ["bad", "2024-01-01", "2024-01-05", "2024-01-02 12:00"])
def test_split6_dates(date):
    grid = Calendar("2024-01-01", "D")
    with pytest.raises(ValueError):
        validation_start(grid, 0, 3, val_split_date=date)
    with pytest.raises(ValueError):
        validation_start(grid, 0, 3, val_split_date="2024-01-02", val_split_fraction=.5)


def test_split1_rolling(pipeline, series):
    split = pipeline(max_encoder_length=5).fit(series(end=15), val_split_date="2024-01-11")
    ds = split.validation.dataset
    assert ds.decoded_index.time_idx_first_prediction.tolist() == [10, 11, 12]
    assert ds[0][0]["encoder_target"].tolist() == [6,7,8,9,10]


def test_split3_grid(pipeline, series):
    df = pd.concat([series(end=10).drop(4), series("b", 3, 10)])
    p = pipeline(max_prediction_length=2, max_encoder_length=3)
    a = p.fit(df, val_split_date="2024-01-09")
    b = p.fit(df, val_split_fraction=.2)
    assert a.first_val_idx == b.first_val_idx == 8
    for stage in ("training", "validation"):
        assert getattr(a, stage).report.windows == getattr(b, stage).report.windows
    assert set(b.validation.report.counts) == {("a",), ("b",)}


@pytest.mark.parametrize("adaptive", [False, True])
def test_split4_frozen(pipeline, series, adaptive):
    df = series()
    changed = df.copy()
    changed.loc[14:, ["sales", "price"]] += 1000
    changed.loc[14:, "category"] = "new"
    p = pipeline(target_normalizer=EncoderNormalizer() if adaptive else GroupNormalizer(groups=["store"]),
                 time_varying_unknown_reals=["price"], time_varying_unknown_categoricals=["category"])
    a, b = [p.fit(frame, val_split_fraction=.3) for frame in (df, changed)]
    for result in (a,b):
        params = result.validation.dataset.get_parameters()
        assert params["categorical_encoders"]["category"].classes_ == {"nan":0, "known":1}
        assert params["scalers"]["price"].mean_[0] == 15
    torch.testing.assert_close(a.training.dataset.data["reals"], b.training.dataset.data["reals"])
    def scales(result):
        return next(iter(result.validation.dataset.to_dataloader(train=False)))[0]["target_scale"]
    left, right = scales(a), scales(b)
    torch.testing.assert_close(left[0], right[0])
    if adaptive:
        assert left[1,0] != right[1,0]
    else:
        torch.testing.assert_close(left, right)


def test_split5_boundaries(pipeline, series):
    df = pd.concat([series(), series("b", 2, 18), series("c", 3, 13)])
    split = pipeline().fit(df, val_split_fraction=.3)
    assert split.training.dataset.decoded_index.time_idx_last.max() < 14
    assert split.validation.dataset.decoded_index.time_idx_first_prediction.min() >= 14
    assert ("c",) in split.validation.report.excluded


@pytest.mark.parametrize("lag", [0, 2])
def test_split7_coverage(pipeline, series, lag):
    p = pipeline(lags={"sales":[lag]} if lag else None)
    # At the boundary one group has exactly P+lag history and one is a row short.
    start = 15-4-lag
    df = pd.concat([series(), series("exact", start), series("short", start+1)])
    split = p.fit(df, val_split_date="2024-01-15")
    train, val = split.training.report, split.validation.report
    assert train.summary["requested"] == 3 and train.summary["included"] == 1
    assert train.counts[("a",)] == 8-lag
    assert train.excluded[("exact",)]["observations"] == 4+lag
    assert val.counts[("exact",)] == 4 and val.counts[("short",)] == 3
    assert val.requirements["max_lag"] == lag
    assert val.requirements["encoder"] == (4,4)
    with pytest.raises(NoEligibleWindows, match="training"):
        p.fit(series(), val_split_date=f"2024-01-{7+lag:02}")
    with pytest.raises(NoEligibleWindows, match="validation"):
        p.fit(series(), val_split_date="2024-01-19")
    with pytest.raises(KeyError, match="lagged"):
        pipeline(lags={"invalid":[1]}).fit(series(), val_split_fraction=.3)


def test_split8_singletons(pipeline, series):
    def keyed(store, start, shift):
        return series(store, start, 24, shift).assign(region="east")
    df = pd.concat([keyed("a", 1, 0), keyed("b", 12, 10).drop(1), keyed("c", 14, 1000)])
    df.loc[df.store=="c", "category"] = "excluded"
    groups = ["region", "store"]
    p = pipeline(group_ids=groups, target_cols=["sales","cost"],
                 time_varying_known_categoricals=["category"],
                 target_normalizer=MultiNormalizer([GroupNormalizer(groups=groups) for _ in range(2)]))
    split = p.fit(df, val_split_date="2024-01-15")
    report = split.training.report
    assert report.excluded[("east","c")] == dict(observations=1, minimum=2,
                                                 reason="per-series standard normalization")
    assert report.excluded[("east","b")]["observations"] == 2
    assert set(p.fitted["categorical_encoders"]["store"].classes_) == {"a","b"}
    assert "excluded" not in p.fitted["categorical_encoders"]["category"].classes_
    assert split.first_val_idx == 14
    assert min(w["history_start"] for w in split.validation.report.windows
               if w["group"] == ("east", "c")) == pd.Timestamp("2024-01-14")
    for norm in p.fitted["target_normalizer"].normalizers:
        assert len(norm.norm_) == 2
    for part in [split.validation, p.transform(df, stage="evaluation"), p.transform(df, stage="prediction")]:
        assert ("east","c") in part.report.counts
        x, _ = next(iter(part.dataset.to_dataloader(train=False, batch_size=64)))
        mask = x["groups"][:,1] == 2
        assert mask.any()
        for scales, norm in zip(x["target_scale"], p.fitted["target_normalizer"].normalizers):
            expected = torch.tensor(norm.norm_.median().to_numpy(), dtype=scales.dtype)
            assert torch.isfinite(scales).all()
            torch.testing.assert_close(scales[mask], expected.expand_as(scales[mask]))
    with pytest.raises(NoEligibleWindows, match="training"):
        p.fit(df[df.store=="c"], val_split_date="2024-01-15")


@pytest.mark.parametrize("model", ["tft", "deepar"])
@pytest.mark.parametrize("variable", [True, False])
def test_split9_lengths(pipeline, series, model, variable):
    options = dict(min_encoder_length=7, min_prediction_length=3) if variable else {}
    p = pipeline(model=model, max_encoder_length=30, max_prediction_length=7, **options)
    df = pd.concat([series(end=65), series("short", 37, 65)])
    split = p.fit(df, val_split_fraction=.2)
    for part in (split.training, split.validation):
        x, _ = next(iter(part.dataset.to_dataloader(train=False, batch_size=256)))
        enc, dec = x["encoder_lengths"], x["decoder_lengths"]
        assert enc.min() >= (7 if variable else 30) and enc.max() == 30
        assert dec.min() >= (3 if variable else 7) and dec.max() == 7
        assert part.report.labels == dec.sum().item()
        assert (("short",) in part.report.counts) == variable
        if variable:
            assert enc.min() < 30
        if part is split.training:
            assert part.dataset.decoded_index.time_idx_last.max() < 52
        else:
            assert part.dataset.decoded_index.time_idx_first_prediction.min() >= 52
            assert dec.min() == (3 if variable else 7)


def test_split10_publication(pipeline, series):
    p = pipeline(time_varying_known_reals=["promotion"])
    df = series(end=11).assign(promotion=0.)
    for announcement, value in [(7,.1), (8,.3)]:
        df.loc[9, "promotion"] = value
        if announcement == 7:
            ds = p.fit(df, val_split_date="2024-01-08").validation.dataset
        else:
            ds = p.transform(df, first_prediction_idx=7).dataset
        x, _ = next(iter(ds.to_dataloader(train=False)))
        scaler = p.fitted["scalers"]["promotion"]
        col = ds.reals.index("promotion")
        for row, horizon in enumerate([3,2]):
            assert x["decoder_time_idx"][row,horizon-1] == 9
            scaled = x["decoder_cont"][row,horizon-1,col].item()
            assert scaler.inverse_transform([[scaled]])[0,0] == pytest.approx(value)


def test_split7_lag_threshold(pipeline, series):
    for lag in (0, 2):
        p = pipeline(lags={"sales":[lag]} if lag else None)
        missing = series("short", 12-lag, 17)
        exact = series("exact", 11-lag, 17)
        df = pd.concat([series(end=17), missing, exact])
        part = p.fit(df, val_split_date="2024-01-15").validation
        assert part.report.counts == {("a",):1, ("exact",):1}
        assert part.report.excluded[("short",)]["observations"] == 6+lag
        assert part.report.requirements["first_prediction_idx"] == 14
