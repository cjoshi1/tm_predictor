"""Original-unit evaluation for one forecast origin per group."""

import pandas as pd
import pytest
import torch

from tm_predictor.data.split import NoEligibleWindows
from tm_predictor.inference import extract_points, infer, scores


def test_eval1_2_3_scores():
    a = pd.DataFrame(dict(target_kpi="sales", horizon=[1,1,2,2], actual=10.,
                          prediction=[13.,14.,10.,10.]))
    b = a.assign(target_kpi="cost", actual=a.actual*100, prediction=a.prediction*100)
    for weights in ([1,1], [3,42]):
        detail, summary = scores(pd.concat([a,b]).assign(weight=weights*4))
        assert len(detail)==4 and len(summary)==2
        assert detail["count"].tolist()==[2]*4 and summary["count"].tolist()==[4,4]
        assert detail.MAE.tolist()==[3.5,0,350,0]
        assert detail.RMSE.iloc[0]==pytest.approx(12.5**.5)
        smape = (6/23+8/24)/2
        assert detail.SMAPE.iloc[0]==pytest.approx(smape)
        assert summary.MAE.tolist()==[1.75,175]
        assert summary.RMSE.tolist()==[2.5,250]
        assert summary.SMAPE.tolist()==pytest.approx([smape/2]*2)


def test_eval4_filled(predictor, series):
    p = predictor("tft",max_encoder_length=3,max_prediction_length=2,
                  time_varying_known_reals=["price"]).fit(series(), val_split_fraction=.3)
    df = series(end=5).astype({"sales":float})
    df.loc[2,["sales","price"]] = [120,1]
    gap = df.drop(3)
    result = p.evaluate(gap)
    assert result.forecasts.actual.tolist()==[120,5]
    assert result.summary["count"].item()==2
    assert result.report.summary["unique_fills"]==1
    assert result.report.fills == [dict(stage="evaluation",group=("a",),kpi="sales",
        timestamp=pd.Timestamp("2024-01-04"),forecast_origin=pd.Timestamp("2024-01-03"),
        horizon=1,label=120,method="forward_fill")]
    ds = p.pipeline.transform(gap,stage="evaluation").dataset
    x,_ = next(iter(ds.to_dataloader(train=False)))
    scaled = x["decoder_cont"][0,0,ds.reals.index("price")].item()
    assert ds.get_parameters()["scalers"]["price"].inverse_transform([[scaled]])[0,0]==pytest.approx(1)
    df.loc[3,"sales"] = float("nan")
    with pytest.raises(ValueError,match="sales"):
        p.evaluate(df)


def test_eval5_points(predictor, series, monkeypatch):
    from types import SimpleNamespace
    raw = torch.tensor([[[1.,2.,4.,33.]]])
    assert extract_points(raw,[.5,.6,.7,.8]).item()==1
    assert extract_points(raw[...,1]).item()==2
    with pytest.raises(ValueError,match="0.5"):
        extract_points(raw,[.1,.3,.6,.9])
    p = predictor("deepar").fit(series(),val_split_fraction=.3)
    ds = p.pipeline.transform(series(),stage="evaluation").dataset
    def predict(loader, **kwargs):
        assert kwargs["mode"]=="quantiles" and kwargs["mode_kwargs"]=={"quantiles":[.5]}
        return SimpleNamespace(index=None, output=p.model.to_quantiles(
            {"prediction":raw}, use_metric=False, **kwargs["mode_kwargs"]))
    monkeypatch.setattr(p.model,"predict",predict)
    _,outputs,levels,_ = infer(p.model,ds,model_id="deepar",batch_size=1,n_samples=4,quantiles=False)
    assert extract_points(outputs[0],levels[0]).item()==3


def test_eval6_coverage(predictor,series):
    p = predictor().fit(series(), val_split_fraction=.3)
    short = series("short",end=6)
    result = p.evaluate(pd.concat([series(),short]))
    assert result.report.counts=={("a",):1}
    assert result.report.excluded[("short",)]["reason"]
    assert result.summary["count"].item()==3
    assert set(result.forecasts.forecast_origin.dt.day)=={17}
    with pytest.raises(NoEligibleWindows,match="evaluation"):
        p.evaluate(short)


def test_eval2_multiloss_weights(predictor, series):
    from tm_predictor.losses import MAE, MultiLoss

    loss = MultiLoss([MAE(), MAE()], weights=[1.,1.])
    p = predictor("tft", target_cols=["sales","cost"], loss=loss)
    df = pd.concat([series(),series("b",shift=10)])
    p.fit(df,val_split_fraction=.3)
    original = p.evaluate(df)
    p.model.loss.weights[:] = [3.,42.]
    weighted = p.evaluate(df)
    pd.testing.assert_frame_equal(original.by_horizon, weighted.by_horizon)
    pd.testing.assert_frame_equal(original.summary, weighted.summary)
    assert set(weighted.summary.target_kpi)=={"sales","cost"}
