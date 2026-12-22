"""One optional Lightning MLflow run per Optuna trial."""

from contextlib import contextmanager

from lightning.pytorch.loggers import MLFlowLogger
from optuna import TrialPruned


@contextmanager
def trial_run(uri, experiment, trial, model, settings, seed, epochs):
    if not uri:
        yield False
        return
    logger = MLFlowLogger(experiment_name=experiment, tracking_uri=uri,
                          run_name=f"{model}-trial-{trial.number}")
    try:
        trial.set_user_attr("mlflow_run_id", logger.run_id)
        logger.log_hyperparams({
            "trial.model": model, "trial.number": trial.number, "trial.seed": seed,
            "trial.max_epochs": epochs,
            **{f"trial.param.{k}": v for k, v in settings.items()},
        })
        yield logger
    except TrialPruned:
        logger.finalize("KILLED")
        raise
    except Exception:
        logger.finalize("failed")
        raise
    else:
        logger.log_metrics({"best_val_loss": trial.user_attrs["best_val_loss"],
                            "best_epoch": trial.user_attrs["best_epoch"]})
        logger.finalize("success")
