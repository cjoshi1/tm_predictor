"""Gate 3 registry and model validation contracts."""

from registry_fixture import Small, register_small
import pickle

import pandas as pd
import pytest
import torch
from pytorch_forecasting.metrics import (
    MAE, RMSE, MultiLoss, MultivariateNormalDistributionLoss,
    NormalDistributionLoss, QuantileLoss,
)

from tm_predictor.data import TimeSeriesDataSet
from tm_predictor.models import (
    BaseModel, Baseline, DeepAR, IncompatibleModelError, TemporalFusionTransformer,
    get_capabilities, get_model, list_models, register_model, validate_model,
)
from tm_predictor.models import registry


SINGLE = dict(target="a", max_prediction_length=3, max_encoder_length=5,
              time_varying_unknown_reals=["a"])
PAIR = dict(SINGLE, target=["a", "b"], time_varying_unknown_reals=["a", "b"])


def dataset(params):
    values = [float(i + 1) for i in range(24)]
    frame = pd.DataFrame(dict(group="g", time=range(24), a=values, b=values, x=values))
    return TimeSeriesDataSet(frame, time_idx="time", group_ids=["group"], **params)


def test_reg1_distribution():
    with pytest.raises(IncompatibleModelError, match="QuantileLoss"):
        validate_model("deepar", SINGLE, loss=QuantileLoss())
    loss = NormalDistributionLoss()
    assert validate_model(DeepAR, SINGLE, loss=loss)["loss"] is loss


@pytest.mark.parametrize("source", ["setup", "trial", "dataset", "reload"])
@pytest.mark.parametrize("lags,extra,valid", [
    (None, False, True), (None, True, False),
    *[({"a": [i], "b": [i]}, False, i >= 3) for i in range(1, 5)],
    ({"a": [3, 4], "b": [4, 3]}, False, True),
    ({"a": [3], "b": [4]}, False, False),
    ({"b": [3]}, False, False),
], ids=["none", "unknown", "lag1", "lag2", "lag3", "lag4", "equal", "unequal", "omitted"])
def test_reg2_deepar(source, lags, extra, valid):
    params = dict(PAIR, lags=lags)
    if extra:
        params["time_varying_unknown_reals"] = ["a", "b", "x"]
    if source == "dataset":
        params = dataset(params)
    elif source == "reload":
        params = pickle.loads(pickle.dumps(dataset(params).get_parameters()))
    trial = {"hidden_size": 8} if source == "trial" else {}
    if valid:
        assert validate_model("deepar", params, **trial) == trial
    else:
        with pytest.raises(IncompatibleModelError) as error:
            validate_model("deepar", params, **trial)
        if extra:
            assert "x" in str(error.value)
        else:
            for token in ("DeepAR", "H=3", "a", "b", str(lags.get("a", [])), str(lags["b"])):
                assert token in str(error.value)


def test_reg2_tft_short_lag():
    validate_model("tft", dict(SINGLE, lags={"a": [1]}))


@pytest.mark.parametrize("multi", [False, True])
def test_reg3_lengths(multi):
    params = PAIR if multi else SINGLE
    variable = dict(params, min_prediction_length=1)
    def loss(metric):
        return MultiLoss([NormalDistributionLoss(), metric]) if multi else metric
    validate_model("deepar", params, loss=loss(MultivariateNormalDistributionLoss()))
    validate_model("deepar", variable, loss=loss(NormalDistributionLoss()))
    with pytest.raises(IncompatibleModelError, match="constant prediction"):
        validate_model("deepar", variable, loss=loss(MultivariateNormalDistributionLoss()))


def test_reg4_order_and_dimensions():
    loss = MultiLoss([MAE(), QuantileLoss([0.1, 0.5, 0.9])], weights=[2, 1])
    result = validate_model("tft", PAIR, loss=loss, output_size=[1, 3])
    assert result["loss"] is loss and result["output_size"] == [1, 3]
    for wrong in ([3, 1], [1], [1, 2], 1):
        with pytest.raises(IncompatibleModelError, match="output_size"):
            validate_model("tft", PAIR, loss=loss, output_size=wrong)
    with pytest.raises(IncompatibleModelError, match="quantiles"):
        validate_model("tft", PAIR, loss=loss, quantiles=True)
    validate_model("tft", SINGLE, loss=QuantileLoss(), output_size=7, quantiles=True)
    with pytest.raises(IncompatibleModelError):
        validate_model("tft", SINGLE, loss=RMSE(), output_size=2)


def test_reg4_invalid_losses():
    malformed = MultiLoss([MAE(), RMSE()])
    malformed.weights.pop()  # PF checks initial counts, but weights remain mutable.
    for loss in (malformed, MAE(), MultiLoss([MAE()]), MultiLoss([MAE(), NormalDistributionLoss()])):
        with pytest.raises(IncompatibleModelError):
            validate_model("tft", PAIR, loss=loss)
    with pytest.raises(IncompatibleModelError):
        validate_model("deepar", PAIR, loss=MultiLoss([NormalDistributionLoss(), MAE()]))
    with pytest.raises(IncompatibleModelError):
        validate_model("tft", SINGLE, loss=MultiLoss([MAE()]))


@pytest.mark.parametrize("role", [
    "static_categoricals", "static_reals", "time_varying_known_categoricals",
    "time_varying_known_reals", "time_varying_unknown_categoricals", "time_varying_unknown_reals",
])
def test_reg5_roles(role):
    params = dict(SINGLE, **{role: ["x"]})
    validate_model("tft", params)
    with pytest.raises(IncompatibleModelError):
        validate_model("baseline", params)


def test_reg5_baseline():
    assert get_model("baseline") is Baseline
    assert not get_capabilities(Baseline).requires_training
    for params in (SINGLE, PAIR):
        assert validate_model("baseline", params) == {}
    for settings in ({"loss": MAE()}, {"quantiles": True}, {"learning_rate": 0.01}):
        with pytest.raises(IncompatibleModelError):
            validate_model("baseline", SINGLE, **settings)
    with pytest.raises(IncompatibleModelError):
        validate_model("baseline", dict(SINGLE, lags={"a": [3]}))


def test_reg6_routing():
    torch.manual_seed(42)
    data = dataset(SINGLE)
    options = validate_model("tft", data, attention_head_size=2, weight_decay=0.01)
    model = get_model().from_dataset(data, **options)
    assert model.hparams.attention_head_size == 2
    assert model.hparams.weight_decay == 0.01
    for key in ("attention_heads_size", "rnn_layers", "dataset_parameters"):
        with pytest.raises(IncompatibleModelError, match=f"tft.*{key}"):
            validate_model("tft", SINGLE, **{key: 2})


def test_reg7_custom(monkeypatch):
    monkeypatch.setattr(registry, "_registry", registry._registry.copy())
    assert get_model() is TemporalFusionTransformer
    assert set(list_models()) == {"tft", "deepar", "baseline"}
    caps = register_small()

    assert get_model("small") is get_model(Small) is Small
    assert get_capabilities("small") is caps and "small" in list_models()
    assert validate_model(Small, SINGLE, width=2) == {"width": 2}
    for params in (PAIR, dict(SINGLE, static_reals=["x"]), dict(SINGLE, lags={}),
                   dict(SINGLE, min_encoder_length=1)):
        with pytest.raises(IncompatibleModelError):
            validate_model("small", params)
    with pytest.raises(IncompatibleModelError, match="small.*widht"):
        validate_model(Small, SINGLE, widht=2)
    with pytest.raises(ValueError):
        register_model("small", Small, capabilities=caps)
    with pytest.raises(ValueError):
        get_model("encoder_decoder")


def test_reg4_singleton_container():
    params = dict(SINGLE, target=["a"])
    assert dataset(params).multi_target
    with pytest.raises(IncompatibleModelError, match="scalar target"):
        validate_model("tft", params)
    validate_model("deepar", params, loss=MultiLoss([NormalDistributionLoss()]))
    with pytest.raises(IncompatibleModelError, match="MultiLoss"):
        validate_model("deepar", params, loss=NormalDistributionLoss())
    with pytest.raises(IncompatibleModelError, match="output_size"):
        validate_model("tft", SINGLE, loss=MAE(), output_size=True)


@pytest.mark.parametrize("lags", [{"a": 3}, {"a": [3.5]}, {"x": [3]}])
def test_reg2_invalid_lags(lags):
    with pytest.raises(IncompatibleModelError, match="DeepAR.*H=3"):
        validate_model("deepar", dict(SINGLE, lags=lags))


def test_reg6_factory_signature(monkeypatch):
    monkeypatch.setattr(registry, "_registry", registry._registry.copy())

    @register_model("limited", capabilities=get_capabilities())
    class Limited(BaseModel):
        def __init__(self, width=2):
            super().__init__()
            self.width = width

        @classmethod
        def from_dataset(cls, dataset, scale=1):
            return cls(width=scale * 2)

    assert validate_model("limited", SINGLE, scale=3) == {"scale": 3}
    with pytest.raises(IncompatibleModelError, match="limited.*width"):
        validate_model("limited", SINGLE, width=3)
