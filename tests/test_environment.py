"""Gate 1 exercises native dependencies independently of the wrapper."""

from importlib import import_module
from importlib.metadata import version
from pathlib import Path
import os

import lightning.pytorch as pl
from lightning.pytorch.loggers import MLFlowLogger
from mlflow.tracking import MlflowClient
import optuna
from optuna_integration.pytorch_lightning import PyTorchLightningPruningCallback
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet


@pytest.fixture(autouse=True)
def deterministic_cpu():
    pl.seed_everything(42, workers=True)
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def trainer(path, **kwargs):
    return pl.Trainer(
        accelerator="cpu", devices=1, max_epochs=1, default_root_dir=path,
        logger=False, enable_checkpointing=False, enable_progress_bar=False,
        enable_model_summary=False, num_sanity_val_steps=0, **kwargs,
    )


def test_installation():
    """T-PKG-1: check imports and, during lock verification, every pin."""
    for name in ("tm_predictor", "pytorch_forecasting", "numpy", "sklearn",
                 "torch", "pandas", "lightning", "optuna", "optuna_integration", "mlflow"):
        import_module(name)
    if lock := os.getenv("TM_VERIFY_LOCK"):
        for line in Path(lock).read_text().splitlines():
            if line and not line.startswith("#"):
                package, expected = line.split("==")
                assert version(package) == expected, package


def test_native_checkpoint(tmp_path):
    """T-SAVE-4: restore a trusted checkpoint from a real training step."""
    frame = pd.DataFrame({"series": ["A"] * 16, "time_idx": range(16),
                          "sales": [float(i + 1) for i in range(16)]})
    dataset = TimeSeriesDataSet(
        frame, time_idx="time_idx", group_ids=["series"], target="sales",
        time_varying_unknown_reals=["sales"], time_varying_known_reals=["time_idx"],
        max_encoder_length=4, max_prediction_length=2,
    )
    loader = dataset.to_dataloader(train=False, batch_size=4, num_workers=0)
    model = TemporalFusionTransformer.from_dataset(
        dataset, hidden_size=4, attention_head_size=1, dropout=0.0,
        hidden_continuous_size=2, log_interval=-1,
    )
    engine = trainer(tmp_path, limit_train_batches=1)
    engine.fit(model, train_dataloaders=loader)
    assert engine.global_step == 1
    path = tmp_path / "native.ckpt"
    engine.save_checkpoint(path)
    restored = TemporalFusionTransformer.load_from_checkpoint(
        path, map_location="cpu", weights_only=False,
    )
    torch.testing.assert_close(model.state_dict(), restored.state_dict(), rtol=0, atol=0)
    rebuilt = TimeSeriesDataSet.from_parameters(restored.dataset_parameters, frame)
    pd.testing.assert_frame_equal(dataset.decoded_index, rebuilt.decoded_index)
    with torch.inference_mode():
        expected = model.eval()(next(iter(loader))[0]).prediction
        other = rebuilt.to_dataloader(train=False, batch_size=4, num_workers=0)
        actual = restored.eval()(next(iter(other))[0]).prediction
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


class PruningFixture(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.value = torch.nn.Parameter(torch.tensor(2.0))

    def training_step(self, batch, batch_idx):
        return self.value.square()

    def validation_step(self, batch, batch_idx):
        self.log("val_loss", self.value.square(), batch_size=1)

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)


def test_pruning(tmp_path):
    """T-TUNE-1: a real Lightning validation callback must prune the trial."""
    study = optuna.create_study(
        sampler=optuna.samplers.RandomSampler(seed=42),
        pruner=optuna.pruners.ThresholdPruner(upper=1.0),
    )

    def objective(trial):
        callback = PyTorchLightningPruningCallback(trial, monitor="val_loss")
        loader = DataLoader(torch.ones(1))
        engine = trainer(tmp_path, callbacks=[callback])
        engine.fit(PruningFixture(), loader, loader)
        return float(engine.callback_metrics["val_loss"])

    study.optimize(objective, n_trials=1)
    trial, = study.trials
    assert trial.state == optuna.trial.TrialState.PRUNED
    assert trial.intermediate_values[0] == pytest.approx(2.56)


def test_mlflow(tmp_path, monkeypatch):
    """T-TRACK-1: read logged values through an independent local client."""
    monkeypatch.chdir(tmp_path)
    uri = f"sqlite:///{tmp_path / 'tracking.db'}"
    logger = MLFlowLogger(experiment_name="gate1", tracking_uri=uri)
    logger.log_metrics({"fixture_mae": 1.25}, step=3)
    run_id = logger.run_id
    logger.finalize("success")
    client = MlflowClient(tracking_uri=uri)
    run = client.get_run(run_id)
    assert run.data.metrics["fixture_mae"] == 1.25
    assert run.info.status == "FINISHED"
