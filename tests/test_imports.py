"""Gate 2 public API checks."""

from importlib import import_module
import subprocess
import sys

import pytest


EXPORTS = {
    "data": {
        "data": "TimeSeriesDataSet",
        "data.encoders": "EncoderNormalizer GroupNormalizer MultiNormalizer NaNLabelEncoder TorchNormalizer"
    },
    "losses": {
        "metrics": "MAE MAPE RMSE SMAPE MultiLoss PoissonLoss QuantileLoss"
    },
    "metrics": {
        "metrics": "MAE MAPE RMSE SMAPE MultiHorizonMetric"
    },
    "models.nn": {
        "models.nn": "MultiEmbedding",
        "models.temporal_fusion_transformer.sub_modules": "GatedLinearUnit GatedResidualNetwork InterpretableMultiHeadAttention VariableSelectionNetwork"
    }
}


@pytest.mark.parametrize("module", EXPORTS)
def test_export_identity(module):
    public = import_module(f"tm_predictor.{module}")
    expected = set()
    for source, names in EXPORTS[module].items():
        upstream = import_module(f"pytorch_forecasting.{source}")
        for name in names.split():
            expected.add(name)
            assert getattr(public, name) is getattr(upstream, name)
    assert set(public.__all__) == expected


@pytest.mark.parametrize("order", [list(EXPORTS), list(reversed(EXPORTS))],
                         ids=["forward", "reverse"])
def test_clean_imports(order, tmp_path):
    script = "\n".join(f"import tm_predictor.{name}" for name in order)
    subprocess.run([sys.executable, "-I", "-c", script], cwd=tmp_path, check=True)
