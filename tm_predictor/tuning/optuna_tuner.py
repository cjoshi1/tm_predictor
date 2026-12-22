"""Model-specific Optuna trials sharing the public predictor's fit path."""

from copy import copy, deepcopy
import math
from tempfile import TemporaryDirectory

from lightning.pytorch import seed_everything
from lightning.pytorch.callbacks import ModelCheckpoint
import optuna
from optuna_integration.pytorch_lightning import PyTorchLightningPruningCallback
import torch

from ..models import get_capabilities, validate_model
from ..tracking.mlflow_tracker import trial_run


def _settings(model, space, trial):
    if space is None:
        if model == "tft":
            space = {"hidden_size": [16, 32], "attention_head_size": [1, 2, 4]}
        elif model == "deepar":
            space = {"hidden_size": [16, 32], "rnn_layers": [1, 2]}
        else:
            raise ValueError(f"Provide a search_space for {model}")
    if callable(space):
        return dict(space(trial))
    return {name: trial.suggest_categorical(name, choices) for name, choices in space.items()}


def _candidate(predictor, settings):
    candidate = copy(predictor)
    candidate.options = validate_model(
        predictor.model_id, predictor.pipeline.params, **(predictor.options | settings))
    candidate.reports = {}
    candidate.model = candidate.trainer = None
    return candidate


def tune(predictor, frame, *, search_space, n_trials, split_args, refit_best, refit_on,
         seed, sampler, pruner, tracking_uri, experiment_name):
    name = predictor.model_id
    if refit_on not in ("combined", "train"):
        raise ValueError("refit_on must be 'combined' or 'train'")
    if not isinstance(n_trials, int) or n_trials < 1:
        raise ValueError("n_trials must be positive")
    study = optuna.create_study(direction="minimize", sampler=sampler or optuna.samplers.TPESampler(seed=seed),
                                pruner=pruner)
    study.set_user_attr("model", name)
    if not get_capabilities(name).requires_training:
        return study

    def objective(trial):
        settings = _settings(name, search_space, trial)
        candidate = _candidate(predictor, settings)
        trial.set_user_attr("settings", settings)
        trial.set_user_attr("seed", seed)
        seed_everything(seed, workers=True)
        with TemporaryDirectory(prefix="tm-trial-") as directory, trial_run(
            tracking_uri, experiment_name, trial, name, settings, seed, candidate.max_epochs
        ) as logger:
            checkpoint = ModelCheckpoint(dirpath=directory, monitor="val_loss", mode="min",
                                         save_top_k=1, save_on_train_epoch_end=False)
            callbacks = [deepcopy(cb) for cb in predictor.trainer_kwargs.get("callbacks") or ()
                         if not isinstance(cb, ModelCheckpoint)]
            pruning = PyTorchLightningPruningCallback(trial, monitor="val_loss")
            candidate.trainer_kwargs = predictor.trainer_kwargs | dict(
                callbacks=[*callbacks, pruning, checkpoint], logger=logger,
                default_root_dir=directory, enable_checkpointing=True)
            candidate.fit(frame, **split_args)
            pruning.check_pruned()
            if not checkpoint.best_model_path or not math.isfinite(checkpoint.best_model_score):
                raise ValueError(f"{name} trial produced no finite validation checkpoint")
            best = torch.load(checkpoint.best_model_path, map_location="cpu", weights_only=False)
            score = float(checkpoint.best_model_score)
            trial.set_user_attr("best_epoch", int(best["epoch"]))
            trial.set_user_attr("best_val_loss", score)
            return score

    study.optimize(objective, n_trials=n_trials)
    if not refit_best or not study.get_trials(states=(optuna.trial.TrialState.COMPLETE,)):
        return study

    winner = study.best_trial.user_attrs
    fresh = _candidate(predictor, winner["settings"])
    fresh.max_epochs = winner["best_epoch"] + 1
    # Trial stopping rules and step limits must not shorten the selected budget.
    fresh.trainer_kwargs = {k: v for k, v in predictor.trainer_kwargs.items()
                            if k not in {"callbacks", "max_steps", "min_steps", "min_epochs",
                                         "max_time", "fast_dev_run", "limit_train_batches",
                                         "limit_val_batches", "enable_checkpointing"}}
    seed_everything(seed, workers=True)
    if refit_on == "combined":
        pipeline = deepcopy(predictor.pipeline)
        fresh._fit_split(pipeline, pipeline.fit_combined(frame))
    else:
        fresh.fit(frame, **split_args)
    if fresh.trainer.current_epoch != fresh.max_epochs:
        raise RuntimeError("Refit ended before the selected epoch count")
    predictor.__dict__.update(vars(fresh))
    return study
