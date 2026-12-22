"""Gate 6 controlled studies with actual Lightning training and checkpointing."""

import pandas as pd
import pytest
import torch
from lightning.pytorch import Callback, Trainer
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from mlflow.tracking import MlflowClient
import optuna
from optuna_integration.pytorch_lightning import PyTorchLightningPruningCallback

from tm_predictor.data import GroupNormalizer, TimeSeriesDataSet
from tm_predictor.models import IncompatibleModelError


class ControlledLoss(Callback):
    """Set only the validation monitor, leaving training and weights real."""

    def on_validation_epoch_start(self, trainer, pl_module):
        offset = 0 if pl_module.hparams.hidden_size == 4 else 10
        value = [4., 3., 1., 2., 3.][trainer.current_epoch] + offset
        original = pl_module.log

        def log(name, metric, *args, **kwargs):
            if name == "val_loss":
                metric = torch.tensor(value)
            return original(name, metric, *args, **kwargs)

        pl_module.log = log

    def on_validation_epoch_end(self, trainer, pl_module):
        del pl_module.log


def controlled(predictor):
    return predictor("tft", max_epochs=5, trainer_kwargs=dict(
        accelerator="cpu", limit_train_batches=1,
        callbacks=[ControlledLoss(), EarlyStopping("val_loss", patience=2)]))


def grid():
    return optuna.samplers.GridSampler({"hidden_size": [4, 8]}, seed=42)


def test_tune2_best_epoch(predictor, series, monkeypatch, tmp_path):
    """T-TUNE-2. Both trials run beyond the best validation epoch."""
    models = []
    original = Trainer.fit

    def trace(self, model, **kwargs):
        initial = {k: v.clone() for k,v in model.state_dict().items()}
        result = original(self, model, **kwargs)
        models.append((model, initial, self.current_epoch))
        return result

    monkeypatch.setattr(Trainer, "fit", trace)
    p = controlled(predictor)
    study = p.tune(series(), val_split_fraction=.3, n_trials=2,
                   search_space={"hidden_size": [4, 8]}, sampler=grid(), refit_best=True)
    assert study.best_params == {"hidden_size": 4}
    assert study.best_value == 1 and study.best_trial.user_attrs["best_epoch"] == 2
    assert [m[2] for m in models] == [5, 5, 3]
    trial, initial, _ = models[study.best_trial.number]
    assert p.model is models[-1][0] and p.model is not trial
    assert p.model.hparams.hidden_size == 4 and p.max_epochs == 3
    torch.testing.assert_close(models[-1][1], initial, atol=0, rtol=0)
    assert any(not torch.equal(initial[k], v) for k,v in trial.state_dict().items())
    assert not p.trainer.lr_scheduler_configs
    restored = p.load_checkpoint(p.save_checkpoint(tmp_path))
    pd.testing.assert_frame_equal(restored.predict(series()), p.predict(series()))


@pytest.mark.parametrize("scope", ["combined", "train"])
def test_tune3_rows(predictor, series, small_model, scope, monkeypatch):
    """T-TUNE-3. Reassess a singleton with exactly one new observed row."""
    a = series().drop(5)
    b = series("b", 14, 15, shift=50)
    frame = pd.concat([a, b], ignore_index=True)
    frame["source_id"] = range(len(frame))
    test = series("test", 21, 24).assign(source_id=999)
    rows = []
    original = TimeSeriesDataSet.__init__

    from functools import wraps
    @wraps(original)
    def traced(self, data, *args, **kwargs):
        if kwargs.get("min_prediction_idx") is None:
            rows.append(data.source_id.tolist())
        original(self, data, *args, **kwargs)

    monkeypatch.setattr(TimeSeriesDataSet, "__init__", traced)
    p = predictor("small", target_normalizer=GroupNormalizer(groups=["store"]),
                  trainer_kwargs=dict(callbacks=[EarlyStopping("val_loss")]))
    study = p.tune(frame, val_split_date="2024-01-15", search_space={"width":[3]},
                   n_trials=1, refit_on=scope)
    assert study.best_params == {"width":3}
    train_ids = frame[(frame.store=="a") & (frame.date.dt.day<15)].source_id.tolist()
    assert rows == [train_ids, frame.source_id.tolist() if scope=="combined" else train_ids]
    assert not set(test.source_id).intersection(rows[-1])
    params = p.pipeline.fitted
    stores = params["categorical_encoders"]["store"].classes_
    centers = params["target_normalizer"].norm_["center"].tolist()
    if scope=="combined":
        assert stores == {"a":0, "b":1} and centers == pytest.approx([a.sales.mean(),64.5])
        assert not p.trainer.lr_scheduler_configs and not p.trainer.val_dataloaders
        assert not any(isinstance(cb,(EarlyStopping, ModelCheckpoint, PyTorchLightningPruningCallback))
                       for cb in p.trainer.callbacks)
        assert p.first_val_idx is None and "validation" not in p.reports
    else:
        assert stores == {"a":0} and centers == pytest.approx([frame.loc[train_ids,"sales"].mean()])
        assert "validation" in p.reports and p.first_val_idx==14


def test_tune4_tracking(predictor, series, tmp_path, monkeypatch):
    """T-TUNE-4. Compare every controlled trial with an independent MLflow client."""
    monkeypatch.chdir(tmp_path)
    uri = f"sqlite:///{tmp_path / 'tracking.db'}"
    p = controlled(predictor)
    study = p.tune(series(), val_split_fraction=.3, n_trials=2, tracking_uri=uri,
                   search_space={"hidden_size":[4,8]}, sampler=grid(), refit_best=False)
    assert p.model is None
    client = MlflowClient(tracking_uri=uri)
    for trial in study.trials:
        run = client.get_run(trial.user_attrs["mlflow_run_id"])
        assert run.info.status=="FINISHED"
        assert run.data.params["trial.model"] == "tft"
        assert run.data.params["trial.number"] == str(trial.number)
        assert run.data.params["trial.seed"] == "42"
        assert run.data.params["trial.max_epochs"] == "5"
        assert run.data.params["trial.param.hidden_size"] == str(trial.params["hidden_size"])
        assert run.data.metrics["best_val_loss"] == trial.value
        assert run.data.metrics["best_epoch"] == trial.user_attrs["best_epoch"] == 2


@pytest.mark.parametrize("model,key", [("tft","attention_head_size"),("small","width"),
                                        ("deepar","rnn_layers")])
def test_tune5_spaces(predictor, series, small_model, model, key):
    """T-TUNE-5. The first trial is pruned, regardless of its score."""
    class First(optuna.pruners.BasePruner):
        def prune(self, study, trial):
            return trial.number==0

    p = predictor(model)
    study = p.tune(series(), val_split_fraction=.3, n_trials=2, pruner=First(),
                   search_space=lambda trial: {key: trial.suggest_int(key, 1, 2)})
    first, winner = study.trials
    assert first.state == optuna.trial.TrialState.PRUNED and 0 in first.intermediate_values
    assert study.best_trial == winner
    assert set(winner.params)=={key}
    assert p.model.hparams[key] == winner.params[key]


def test_tune5_baseline(predictor, series, monkeypatch):
    """T-TUNE-5. Baseline never enters an objective or a Trainer."""
    def forbidden(*args, **kwargs):
        pytest.fail("Baseline attempted training")
    monkeypatch.setattr(Trainer, "fit", forbidden)
    p = predictor()
    assert not p.tune(series(), search_space=forbidden, val_split_fraction=.3).trials
    assert p.model is None


def test_tune5_rejection(predictor, series):
    """T-TUNE-5. Invalid trial arguments fail before constructing a dataset."""
    with pytest.raises(IncompatibleModelError, match="deepar.*attention_head_size"):
        predictor("deepar").tune(series(), search_space={"attention_head_size":[2]},
                                 val_split_fraction=.3, n_trials=1)


def test_tune5_all_pruned(predictor, series, tmp_path, monkeypatch):
    """T-TUNE-5. No refit or replacement of the previous model without a winner."""
    monkeypatch.chdir(tmp_path)
    uri = f"sqlite:///{tmp_path / 'pruning.db'}"
    p = predictor("tft").fit(series(), val_split_fraction=.3)
    previous = p.model
    study = p.tune(series(), val_split_fraction=.3, n_trials=1, tracking_uri=uri,
                   search_space={"hidden_size":[4]}, pruner=optuna.pruners.ThresholdPruner(upper=-1))
    trial, = study.trials
    assert trial.state == optuna.trial.TrialState.PRUNED and p.model is previous
    run = MlflowClient(tracking_uri=uri).get_run(trial.user_attrs["mlflow_run_id"])
    assert run.info.status == "KILLED" and "best_val_loss" not in run.data.metrics
