"""A small registered PF model shared by registry and persistence tests."""

from dataclasses import replace

from torch import nn

from tm_predictor.losses import SMAPE
from tm_predictor.models import BaseModel, get_capabilities, register_model


class Small(BaseModel):
    def __init__(self, width=1, **kwargs):
        # PF's BaseModel default loss is a shared stateful metric.
        kwargs.setdefault('loss', SMAPE())
        self.save_hyperparameters()
        super().__init__(**kwargs)
        self.network = nn.Sequential(nn.Linear(1, width), nn.ReLU(), nn.Linear(width, 1))

    def forward(self, x):
        last = x["encoder_cont"][:, -1:, :1]
        raw = self.network(last).expand(-1, x["decoder_lengths"].max(), -1)
        return self.to_network_output(prediction=self.transform_output(raw, x["target_scale"]))


def register_small():
    caps = replace(get_capabilities(), supports_multiple_targets=False,
                   supports_static_reals=False, supports_lags=False,
                   requires_constant_encoder_length=True)
    register_model("small", capabilities=caps)(Small)
    return caps
