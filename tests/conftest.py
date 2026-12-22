"""Deterministic daily fixtures for data pipeline integration tests."""

import numpy as np
import pandas as pd
import pytest

from tm_predictor.data.dataset import DataPipeline


@pytest.fixture
def series():
    def build(store="a", start=1, end=20, shift=0):
        days = np.arange(start, end+1)
        return pd.DataFrame(dict(store=store, date=pd.Timestamp("2024-01-01") +
                                 pd.to_timedelta(days-1, unit="D"), sales=days+shift,
                                 cost=days*.5+shift, price=days*2., category="known"))
    return build


@pytest.fixture
def pipeline():
    def build(**kwargs):
        options = dict(time_col="date", freq="D", group_ids=["store"], target_cols=["sales"],
                       max_encoder_length=4, max_prediction_length=3)
        return DataPipeline(**(options | kwargs))
    return build


@pytest.fixture
def predictor():
    import torch
    from lightning.pytorch import seed_everything
    from tm_predictor import TMPredictor

    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    seed_everything(42, workers=True)

    def build(model="baseline", **kwargs):
        options = dict(time_col="date", freq="D", group_ids=["store"], target_cols=["sales"],
                       max_encoder_length=4, max_prediction_length=3, batch_size=8, n_samples=20,
                       max_epochs=1, trainer_kwargs=dict(accelerator="cpu", limit_train_batches=2))
        if model == "tft":
            options.update(hidden_size=4, attention_head_size=1, hidden_continuous_size=2,
                           dropout=0.)
        elif model == "deepar":
            options.update(hidden_size=4, rnn_layers=1, dropout=0.)
        return TMPredictor(model=model, **(options | kwargs))
    yield build
    torch.set_num_threads(previous)


@pytest.fixture
def small_model(monkeypatch):
    from registry_fixture import Small, register_small
    from tm_predictor.models import registry
    monkeypatch.setattr(registry, "_registry", registry._registry.copy())
    register_small()
    return Small
