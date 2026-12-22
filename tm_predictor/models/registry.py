"""Model lookup and preflight checks shared by setup, tuning and restoration."""

from collections.abc import Mapping
from dataclasses import dataclass
from inspect import Parameter, signature
from numbers import Integral

from pytorch_forecasting import (
    BaseModel, Baseline, DeepAR, TemporalFusionTransformer, TimeSeriesDataSet,
)
from pytorch_forecasting.metrics import (
    MAE, RMSE, SMAPE, DistributionLoss, MultiLoss, MultivariateDistributionLoss,
    NormalDistributionLoss, QuantileLoss,
)


class IncompatibleModelError(ValueError):
    """The selected model cannot use the requested configuration."""


@dataclass(frozen=True)
class ModelCapabilities:
    supports_multiple_targets: bool
    allowed_loss_classes: tuple[type, ...]
    supports_lags: bool
    supports_extra_unknown_covariates: bool
    supports_static_categoricals: bool
    supports_static_reals: bool
    supports_time_varying_known_categoricals: bool
    supports_time_varying_unknown_categoricals: bool
    requires_constant_prediction_length: bool = False
    requires_constant_encoder_length: bool = False
    supports_quantile_output: bool = False
    requires_training: bool = True
    supports_time_varying_known_reals: bool = True


_registry: dict[str, tuple[type[BaseModel], ModelCapabilities]] = {}


def register_model(name, model_class=None, *, capabilities: ModelCapabilities):
    """Register a PF class directly or as a decorator."""
    def register(cls):
        if not isinstance(name, str) or not name.strip() or name in _registry:
            raise ValueError(f"Invalid or duplicate model identifier {name!r}")
        if not isinstance(cls, type) or not issubclass(cls, BaseModel):
            raise TypeError("Expected a PyTorch Forecasting BaseModel subclass")
        if not isinstance(capabilities, ModelCapabilities):
            raise TypeError("Expected ModelCapabilities")
        if any(cls is registered for registered, _ in _registry.values()):
            raise ValueError(f"{cls.__name__} is already registered")
        _registry[name] = (cls, capabilities)
        return cls

    return register if model_class is None else register(model_class)


def list_models() -> list[str]:
    return list(_registry)


def _resolve(model):
    if isinstance(model, str) and model in _registry:
        return model
    for name, (cls, _) in _registry.items():
        if cls is model:
            return name
    raise ValueError(f"Unknown model {model!r}. Registered models: {list_models()}")


def get_model(name_or_class="tft") -> type[BaseModel]:
    return _registry[_resolve(name_or_class)][0]


def get_capabilities(name_or_class="tft") -> ModelCapabilities:
    return _registry[_resolve(name_or_class)][1]


register_model("tft", TemporalFusionTransformer, capabilities=ModelCapabilities(
    supports_multiple_targets=True, allowed_loss_classes=(QuantileLoss, MAE, RMSE, SMAPE),
    supports_lags=True, supports_extra_unknown_covariates=True,
    supports_static_categoricals=True, supports_static_reals=True,
    supports_time_varying_known_categoricals=True,
    supports_time_varying_unknown_categoricals=True, supports_quantile_output=True,
))
register_model("deepar", DeepAR, capabilities=ModelCapabilities(
    supports_multiple_targets=True, allowed_loss_classes=(DistributionLoss,),
    supports_lags=True, supports_extra_unknown_covariates=False,
    supports_static_categoricals=True, supports_static_reals=True,
    supports_time_varying_known_categoricals=True,
    supports_time_varying_unknown_categoricals=False, supports_quantile_output=True,
))
register_model("baseline", Baseline, capabilities=ModelCapabilities(
    supports_multiple_targets=True, allowed_loss_classes=(),
    supports_lags=False, supports_extra_unknown_covariates=False,
    supports_static_categoricals=False, supports_static_reals=False,
    supports_time_varying_known_categoricals=False,
    supports_time_varying_unknown_categoricals=False,
    supports_time_varying_known_reals=False, requires_training=False,
))


def _check_roles(name, caps, params, targets):
    for role in ("static_categoricals", "static_reals", "time_varying_known_reals",
                 "time_varying_known_categoricals", "time_varying_unknown_categoricals"):
        if params.get(role) and not getattr(caps, f"supports_{role}"):
            raise IncompatibleModelError(f"{name} does not support {role}")
    extra = set(params.get("time_varying_unknown_reals") or ()) - set(targets)
    if extra and not caps.supports_extra_unknown_covariates:
        raise IncompatibleModelError(f"{name} rejects extra unknown reals {sorted(extra)}")

    lags = params.get("lags")
    if lags is None:
        return
    if not caps.supports_lags:
        raise IncompatibleModelError(f"{name} does not support lags")
    if name == "deepar":
        horizon = params["max_prediction_length"]
        if not isinstance(lags, Mapping) or any(
            not isinstance(values, (list, tuple))
            or any(type(k) is bool or not isinstance(k, Integral) for k in values)
            for values in lags.values()
        ):
            raise IncompatibleModelError(
                f"DeepAR requires integer lag lists for {targets}, H={horizon}, lags {lags}"
            )
        sets = {target: set(lags.get(target, ())) for target in targets}
        first = sets[targets[0]]
        if (set(lags) - set(targets) or any(s != first for s in sets.values())
                or any(k < horizon for k in first)):
            raise IncompatibleModelError(
                f"DeepAR requires identical target lag sets with each lag >= H={horizon}. "
                f"Targets {targets}, lags {dict.fromkeys(targets, []) | dict(lags)}"
            )


def _check_loss(name, caps, params, targets, loss, output_size, quantiles):
    # PF selects multi-target mode by container type, even for one KPI.
    multi = isinstance(params["target"], (list, tuple))
    if multi and len(targets) == 1 and name == "tft" and (
        not isinstance(loss, MultiLoss) or output_size is None
    ):
        raise IncompatibleModelError(
            "tft expects a scalar target name for automatic single-target output sizing"
        )
    if loss is None and name in ("tft", "deepar"):
        default = QuantileLoss if name == "tft" else NormalDistributionLoss
        components = [default() for _ in targets]
    elif isinstance(loss, MultiLoss):
        components = loss.metrics
        if not multi or len(components) != len(targets) or len(loss.weights) != len(targets):
            raise IncompatibleModelError(f"{name} MultiLoss metrics and weights must match {targets}")
    elif loss is not None:
        if multi:
            raise IncompatibleModelError(f"{name} requires MultiLoss for {targets}")
        components = [loss]
    else:
        components = []

    widths = []
    fixed = caps.requires_constant_prediction_length
    for target, metric in zip(targets, components):
        if isinstance(metric, MultiLoss) or not isinstance(metric, caps.allowed_loss_classes):
            raise IncompatibleModelError(f"{name} rejects {type(metric).__name__} for {target}")
        fixed |= isinstance(metric, MultivariateDistributionLoss)
        if isinstance(metric, QuantileLoss):
            widths.append(len(metric.quantiles))
        elif isinstance(metric, DistributionLoss):
            widths.append(len(metric.distribution_arguments))
        else:
            widths.append(1)

    if fixed and params.get("min_prediction_length") not in (None, params["max_prediction_length"]):
        raise IncompatibleModelError(f"{name} requires constant prediction length")
    if quantiles and (not caps.supports_quantile_output or not components or any(
        not isinstance(m, (DistributionLoss, QuantileLoss)) for m in components
    )):
        raise IncompatibleModelError(f"{name} cannot provide quantiles with this loss")
    if output_size is not None:
        expected = widths if multi else (widths[0] if widths else None)
        sizes = output_size if isinstance(output_size, list) else [output_size]
        if (name == "deepar" or not widths or any(type(n) is not int for n in sizes)
                or output_size != expected):
            raise IncompatibleModelError(f"{name} incompatible output_size={output_size} for {targets}")


# PF forwards these BaseModel settings through **kwargs. Dataset-derived arguments
# remain under from_dataset's control even when visible in the constructor.
_TRAINING = {
    "learning_rate", "log_interval", "log_val_interval", "log_gradient_flow",
    "logging_metrics", "reduce_on_plateau_patience", "reduce_on_plateau_reduction",
    "reduce_on_plateau_min_lr", "weight_decay", "optimizer_params", "optimizer",
}
_MODEL_SETTINGS = {
    TemporalFusionTransformer: {
        "hidden_size", "lstm_layers", "dropout", "attention_head_size",
        "hidden_continuous_size", "hidden_continuous_sizes", "embedding_sizes",
        "monotone_constraints", "share_single_variable_networks", "causal_attention",
        "mask_bias",
    },
    DeepAR: {
        "cell_type", "hidden_size", "rnn_layers", "dropout", "embedding_sizes",
        "n_validation_samples", "n_plotting_samples",
    },
    Baseline: set(),
}


def _keywords(method):
    return {key for key, p in signature(method).parameters.items()
            if p.kind in (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY)}


def validate_model(model, dataset, *, loss=None, output_size=None, quantiles=False, **kwargs):
    """Validate PF dataset parameters or a dataset and return model factory kwargs.

    Use the effective dataset parameters for each trial and revalidate saved
    parameters on restore. Quantiles is a prediction request, never a model kwarg.
    """
    name = _resolve(model)
    cls, caps = _registry[name]
    params = dataset.get_parameters() if isinstance(dataset, TimeSeriesDataSet) else dataset
    target = params["target"]
    targets = [target] if isinstance(target, str) else list(target)
    if not targets or len(set(targets)) != len(targets):
        raise IncompatibleModelError(f"{name} requires distinct targets")
    if not isinstance(target, str) and not caps.supports_multiple_targets:
        raise IncompatibleModelError(f"{name} does not support multiple targets")
    if caps.requires_constant_encoder_length and params.get("min_encoder_length") not in (
        None, params["max_encoder_length"]
    ):
        raise IncompatibleModelError(f"{name} requires constant encoder length")
    _check_roles(name, caps, params, targets)
    _check_loss(name, caps, params, targets, loss, output_size, quantiles)

    allowed = set()
    if caps.requires_training:
        allowed = _keywords(cls.from_dataset) - {"dataset"}
        init = _keywords(cls.__init__) - {"self"}
        if any(p.kind == Parameter.VAR_KEYWORD
               for p in signature(cls.from_dataset).parameters.values()):
            allowed |= init & _MODEL_SETTINGS.get(cls, init)
        if cls in _MODEL_SETTINGS:
            allowed |= init & {"loss", "output_size"}
            allowed |= _TRAINING & _keywords(BaseModel.__init__)
    if loss is not None:
        kwargs["loss"] = loss
    if output_size is not None:
        kwargs["output_size"] = output_size
    unused = kwargs.keys() - allowed
    if unused:
        raise IncompatibleModelError(f"{name} unused model arguments {sorted(unused)}")
    return kwargs
