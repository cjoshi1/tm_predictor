"""Gate 5 public API and native reference checks."""

import pandas as pd
import pytest
import torch
from pytorch_forecasting.metrics import MAE, QuantileLoss

from tm_predictor.models import Baseline


@pytest.mark.parametrize("targets", [["sales"], ["sales","cost"]])
def test_e2e1_baseline(predictor, series, targets, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Baseline must skip training and from_dataset")
    monkeypatch.setattr(Baseline, "from_dataset", forbidden)
    monkeypatch.setattr(Baseline, "configure_optimizers", forbidden)
    monkeypatch.setattr("tm_predictor.predictor.Trainer", forbidden)
    frame = pd.concat([series(), series("b", shift=100)], ignore_index=True)
    frame["sales"] *= 10
    p = predictor(target_cols=targets).fit(frame, val_split_fraction=.3)
    for end in (17,18):
        test = frame[frame.date.dt.day <= end].copy()
        result = p.predict(test)
        assert list(result) == ["store","date","forecast_origin","horizon","target_kpi","prediction"]
        for (store, target), rows in result.groupby(["store","target_kpi"]):
            last = end-3+(100 if store=="b" else 0)
            expected = last*10 if target=="sales" else (end-3)/2+(100 if store=="b" else 0)
            assert rows.prediction.tolist() == [expected]*3
        test.loc[test.date.dt.day > end-3, targets] = 9999
        pd.testing.assert_frame_equal(result, p.predict(test))


@pytest.mark.parametrize("targets", [["sales"], ["sales","cost"]])
def test_e2e3_deepar(predictor, series, targets):
    frame = pd.concat([series(), series("b", shift=20)])
    p = predictor("deepar", target_cols=targets).fit(frame, val_split_fraction=.3)
    ds = p.pipeline.transform(frame, stage="evaluation").dataset
    loader = ds.to_dataloader(train=False, batch_size=p.batch_size)
    for levels in ([.5], [.1,.5,.9]):
        torch.manual_seed(77)
        reference = p.model.predict(loader, mode="quantiles", mode_kwargs={"quantiles":levels},
                                    n_samples=p.n_samples, trainer_kwargs=dict(
                                        accelerator="cpu", devices=1, logger=False, enable_progress_bar=False))
        torch.manual_seed(77)
        points = p.predict(frame, quantiles=levels if len(levels)>1 else False)
        for target, raw in zip(targets, reference if len(targets)>1 else [reference]):
            result = points[points.target_kpi==target]
            expected = raw[...,levels.index(.5)].flatten()
            torch.testing.assert_close(torch.tensor(result.prediction.tolist()), expected)
            assert torch.isfinite(expected).all()
            if len(levels)>1:
                for i, level in enumerate(levels):
                    torch.testing.assert_close(torch.tensor(result[f"q_{level}"].tolist()), raw[...,i].flatten())
            else:
                assert "q_0.5" not in points
    torch.manual_seed(77)
    evaluation = p.evaluate(frame)
    torch.manual_seed(77)
    reference_points = p.predict(frame)
    keys = ["store","date","forecast_origin","horizon","target_kpi"]
    pd.testing.assert_series_equal(
        evaluation.forecasts.set_index(keys).prediction.sort_index(),
        reference_points.set_index(keys).prediction.sort_index(),
    )
    truth = frame.melt(id_vars=["store", "date"], value_vars=targets,
                       var_name="target_kpi", value_name="source")
    checked = evaluation.forecasts.merge(truth, on=["store", "date", "target_kpi"],
                                         how="left", validate="one_to_one")
    assert (checked.actual == checked.source).all()
    for row in evaluation.by_horizon.itertuples():
        data = evaluation.forecasts
        data = data[(data.target_kpi==row.target_kpi) & (data.horizon==row.horizon)]
        err = (data.prediction-data.actual).abs()
        assert row.MAE == pytest.approx(err.mean())
        assert row.RMSE == pytest.approx((err**2).mean()**.5)
        assert row.SMAPE == pytest.approx((2*err/(data.actual.abs()+data.prediction.abs())).mean())


@pytest.mark.parametrize("levels", [None, [.1,.5,.6,.8,.9]])
def test_e2e5_tft(predictor, series, levels):
    kwargs = {} if levels is None else {"loss":QuantileLoss(levels)}
    p = predictor("tft", **kwargs).fit(series(), val_split_fraction=.3)
    points = p.predict(series(), quantiles=True)
    assert list(points)[6:] == [f"q_{q}" for q in (levels or QuantileLoss().quantiles)]
    assert points.prediction.equals(points["q_0.5"])
    assert len(p.predict(series()).columns) == 6


def test_e2e9_integer(predictor, series):
    p = predictor("tft", loss=MAE()).fit(series(), val_split_fraction=.3)
    a, b = series(), series().astype({"sales":float})
    pd.testing.assert_frame_equal(p.predict(a), p.predict(b))
    pd.testing.assert_frame_equal(p.evaluate(a).summary, p.evaluate(b).summary)


def test_e2e2_improvement(predictor, series, record_testsuite_property):
    from lightning.pytorch import Callback

    class Objective(Callback):
        @torch.no_grad()
        def measure(self, trainer, model):
            model.eval()
            x, (y, _) = next(iter(trainer.val_dataloaders))
            value = (model(x)["prediction"].squeeze(-1)-y).abs().mean().item()
            model.train()
            return value

        def on_train_start(self, trainer, pl_module):
            self.initial = self.measure(trainer, pl_module)

        def on_train_end(self, trainer, pl_module):
            self.final = self.measure(trainer, pl_module)

    objective = Objective()
    df = series(end=80)
    df["sales"] = (df.sales % 2) * 10. + 20.
    df["price"] = df.sales.copy()
    p = predictor("tft",loss=MAE(), time_varying_known_reals=["price"],
                  learning_rate=.02, batch_size=16, max_epochs=6,
                  trainer_kwargs=dict(accelerator="cpu",callbacks=[objective]))
    p.fit(df,val_split_fraction=.25)
    record_testsuite_property("initial_mae",objective.initial)
    record_testsuite_property("final_mae",objective.final)
    assert objective.final < objective.initial
    assert torch.isfinite(torch.tensor(p.predict(df).prediction.tolist())).all()
    assert torch.isfinite(torch.tensor(p.evaluate(df).summary[["MAE","SMAPE","RMSE"]].values)).all()


def test_e2e6_affine(predictor, series):
    from tm_predictor.data import MultiNormalizer, GroupNormalizer
    from tm_predictor.losses import MultiLoss
    from tm_predictor.inference import extract_points
    p = predictor("tft",target_cols=["sales","cost"],loss=MultiLoss([MAE(),MAE()]),
                  target_normalizer=MultiNormalizer([GroupNormalizer(),GroupNormalizer()]))
    p.fit(series(),val_split_fraction=.3)
    raw = torch.tensor([[[0.],[2.]]])
    result = p.model.transform_output([raw,raw], [torch.tensor([[100.,10.]]),torch.tensor([[5.,3.]])])
    assert [extract_points(value).tolist() for value in result] == [[[100.,120.]],[[5.,11.]]]


def test_e2e8_registered(predictor, series, small_model):
    p = predictor("small",width=3).fit(series(),val_split_fraction=.3)
    assert type(p.model) is small_model and p.model.network[0].out_features==3
    assert p.trainer.global_step>0
    assert list(p.predict(series()))==["store","date","forecast_origin","horizon","target_kpi","prediction"]
    assert torch.isfinite(torch.tensor(p.evaluate(series()).summary[["MAE","SMAPE","RMSE"]].values)).all()
