"""Gate 5 trusted native bundles reopened in isolated Python interpreters."""

import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest
import torch

from tm_predictor import TMPredictor
from tm_predictor.data import GroupNormalizer

REOPEN = """
import sys
from pathlib import Path
import pandas as pd
import torch
from tm_predictor import TMPredictor
torch.set_num_threads(1)
if sys.argv[1] == "small":
    try:
        TMPredictor.load_checkpoint("bundle")
    except ValueError as error:
        assert "Unknown model" in str(error)
    else:
        raise AssertionError("Missing registration accepted")
    sys.path.insert(0, sys.argv[2])
    from registry_fixture import register_small
    register_small()
p = TMPredictor.load_checkpoint("bundle")
assert p.model_id == sys.argv[1]
df = pd.read_pickle("data.pkl")
torch.manual_seed(77)
p.predict(df).to_pickle("points.pkl")
torch.save(p.model.state_dict(),"weights.pt")
params = p.pipeline.fitted
ds = p.pipeline.transform(df, first_prediction_idx=p.first_val_idx).dataset
assert ds.decoded_index.time_idx_first_prediction.min() >= p.first_val_idx
torch.save(dict(meta=p._metadata(), vocab={k:v.classes_ for k,v in params["categorical_encoders"].items()},
                norm=params["target_normalizer"].norm_, options=p.options,
                scaler=params["scalers"]["price"].mean_ if "price" in params["scalers"] else None),
           "state.pt")
"""


def round_trip(p, frame, tmp_path):
    bundle = p.save_checkpoint(tmp_path/"bundle")
    frame.to_pickle(tmp_path/"data.pkl")
    torch.manual_seed(77)
    expected = p.predict(frame)
    subprocess.run([sys.executable,"-I","-c",REOPEN,p.model_id,str(Path(__file__).parent)],
                   cwd=tmp_path,check=True,timeout=90)
    got = pd.read_pickle(tmp_path/"points.pkl")
    pd.testing.assert_frame_equal(got.drop(columns="prediction"),expected.drop(columns="prediction"))
    torch.testing.assert_close(torch.tensor(got.prediction.tolist()),
                               torch.tensor(expected.prediction.tolist()),rtol=1e-5,atol=1e-6)
    torch.testing.assert_close(torch.load(tmp_path/"weights.pt",weights_only=True),
                               p.model.state_dict(),rtol=0,atol=0)
    saved = torch.load(tmp_path/"state.pt",weights_only=False)
    params = p.pipeline.fitted
    assert saved["meta"] == p._metadata() and saved["options"] == p.options
    assert saved["vocab"] == {k:v.classes_ for k,v in params["categorical_encoders"].items()}
    if saved["scaler"] is not None:
        assert (saved["scaler"] == params["scalers"]["price"].mean_).all()
    norms = saved["norm"]
    if isinstance(norms, list):
        for a,b in zip(norms,params["target_normalizer"].norm_,strict=True):
            pd.testing.assert_frame_equal(a,b)
    else:
        pd.testing.assert_frame_equal(norms,params["target_normalizer"].norm_)
    return bundle


@pytest.mark.parametrize("model",["tft","deepar"])
def test_save1_2_3_trained(predictor, series, tmp_path, model):
    frame = pd.concat([series(),series("b",shift=100)])
    frame["date"] = pd.date_range("2023-02-01",periods=20,freq="QS-FEB").tolist()*2
    p = predictor(model,freq="QS-FEB",time_varying_known_reals=["price"],
                  static_categoricals=["store"],target_normalizer=GroupNormalizer(groups=["store"]))
    p.fit(frame,val_split_fraction=.3)
    bundle = round_trip(p,frame,tmp_path)
    assert {f.name for f in bundle.iterdir()}=={"metadata.json","model.ckpt"}
    ckpt = torch.load(bundle/"model.ckpt",map_location="cpu",weights_only=False)
    assert ckpt["dataset_parameters"]["categorical_encoders"]["store"].classes_=={"a":0,"b":1}
    meta = json.loads((bundle/"metadata.json").read_text())
    assert meta["calendar"] == dict(time_idx_origin_date="2023-02-01T00:00:00",freq="QS-FEB",
                                    multiplier=1,anchor="FEB",alignment="start",timezone="naive")
    assert meta["versions"]["pytorch-forecasting"]=="1.8.0"
    assert meta["model"]==model and meta["n_samples"]==20


def test_save5_custom(predictor, series, tmp_path, small_model):
    p = predictor("small",width=3,target_normalizer=GroupNormalizer(groups=["store"]))
    p.fit(series(),val_split_fraction=.3)
    bundle = round_trip(p,series(),tmp_path)
    state = torch.load(bundle/"model.ckpt",weights_only=False)
    state.pop("dataset_parameters")
    torch.save(state,bundle/"model.ckpt")
    with pytest.raises(ValueError,match="missing fitted dataset"):
        TMPredictor.load_checkpoint(bundle)
    p.save_checkpoint(bundle)
    meta = json.loads((bundle/"metadata.json").read_text())
    meta["schema"]["max_prediction_length"]+=1
    (bundle/"metadata.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError,match="Incompatible dataset"):
        TMPredictor.load_checkpoint(bundle)


@pytest.mark.parametrize("multi", [False,True])
def test_save6_baseline(predictor, series, tmp_path, multi):
    from tm_predictor.data import MultiNormalizer
    targets = ["sales","cost"] if multi else ["sales"]
    norms = [GroupNormalizer(groups=["store"]) for _ in targets]
    p = predictor(target_cols=targets,target_normalizer=MultiNormalizer(norms) if multi else norms[0])
    frame = pd.concat([series(),series("b",shift=10)])
    p.fit(frame,val_split_fraction=.3)
    bundle = round_trip(p,frame,tmp_path)
    assert {f.name for f in bundle.iterdir()}=={"metadata.json","dataset.pt"}


def test_save1_resave_after_prediction(predictor, series, tmp_path):
    from tm_predictor.losses import QuantileLoss
    p = predictor("tft",loss=QuantileLoss([.1,.5,.9]),static_categoricals=["store"])
    p.fit(series(), val_split_fraction=.3)
    expected = p.predict(series(),quantiles=True)
    restored = TMPredictor.load_checkpoint(p.save_checkpoint(tmp_path/"original"))
    pd.testing.assert_frame_equal(expected,restored.predict(series(),quantiles=True))
    reopened = TMPredictor.load_checkpoint(restored.save_checkpoint(tmp_path/"another"))
    pd.testing.assert_frame_equal(expected,reopened.predict(series(),quantiles=True))
    assert reopened.pipeline.group_features == p.pipeline.group_features
