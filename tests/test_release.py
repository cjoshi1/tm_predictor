"""T-REL-1. Verify the installed core surface independently from the source tree."""

from importlib.metadata import distribution
from importlib.util import find_spec
import os
from pathlib import Path
import sys

import pytest

import tm_predictor
from tm_predictor import TMPredictor
from tm_predictor.models import Baseline, DeepAR, TemporalFusionTransformer, get_model, list_models


def test_rel1_core():
    """T-REL-1. Registered models and packaging boundaries for the core wheel."""
    package = distribution("tm-predictor")
    assert package.version == "0.1.0"
    if os.environ.get("TM_VERIFY_CORE_WHEEL"):
        assert Path(tm_predictor.__file__).resolve().is_relative_to(Path(sys.prefix))
        assert package.locate_file("tm_predictor/__init__.py").resolve() == Path(tm_predictor.__file__).resolve()
        files = {str(item) for item in package.files}
        assert "tm_predictor/tuning/optuna_tuner.py" in files
        assert "tm_predictor/tracking/mlflow_tracker.py" in files
        assert not any("encoder_decoder" in f or "/transformer/" in f for f in files)
    assert find_spec("tm_predictor.models.transformer") is None
    assert set(list_models()) == {"tft", "deepar", "baseline"}
    assert get_model() is TemporalFusionTransformer
    assert get_model("deepar") is DeepAR
    assert get_model("baseline") is Baseline
    with pytest.raises(ValueError, match="encoder_decoder"):
        get_model("encoder_decoder")
    predictor = TMPredictor(time_col="date", freq="D", group_ids=["store"], target_cols=["sales"],
                            max_encoder_length=4, max_prediction_length=3)
    assert predictor.model_id == "tft"
