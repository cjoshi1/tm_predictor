"""Shared calendar boundaries and reporting over PF's actual window index."""

from dataclasses import dataclass, field
import logging
from decimal import Decimal, InvalidOperation


def validation_start(calendar, first, last, *, val_split_date=None, val_split_fraction=None):
    if (val_split_date is None) == (val_split_fraction is None):
        raise ValueError("Specify exactly one validation date or fraction")
    if val_split_date is not None:
        boundary = calendar.index(val_split_date)
        if not first < boundary <= last:
            raise ValueError("Validation date must leave training and validation data")
        return boundary
    try:
        fraction = Decimal(str(val_split_fraction))
    except InvalidOperation as error:
        raise ValueError("Invalid validation fraction") from error
    if not fraction.is_finite() or not 0 < fraction < 1:
        raise ValueError("Validation fraction must be finite and between zero and one")
    steps = int(fraction * (int(last) - int(first) + 1))
    if not steps:
        raise ValueError("val_split_fraction leaves no validation steps")
    return last + 1 - steps


class NoEligibleWindows(ValueError):
    def __init__(self, report):
        self.report = report
        super().__init__(f"{report.stage}: no eligible windows. {report.excluded}")


@dataclass
class Coverage:
    stage: str
    requested: list
    requirements: dict
    excluded: dict = field(default_factory=dict)
    counts: dict = field(default_factory=dict)
    windows: list = field(default_factory=list)
    fills: list = field(default_factory=list)
    labels: int = 0

    @property
    def summary(self):
        unique = {(r["group"], r["kpi"], r["timestamp"]) for r in self.fills}
        return dict(stage=self.stage, requested=len(self.requested), included=len(self.counts),
                    excluded=len(self.excluded), windows=len(self.windows), labels=self.labels,
                    unique_fills=len(unique), occurrences=len(self.fills),
                    percentage=100 * len(self.fills) / self.labels if self.labels else 0.0)


def coverage(stage, frame, dataset, params, calendar, excluded, boundary):
    groups = params["group_ids"]
    sources = {key: rows.set_index("time_idx") for key, rows in
               frame.groupby(groups, observed=True, sort=False)}
    lag = max((k for values in (params.get("lags") or {}).values() for k in values), default=0)
    requirements = dict(max_lag=lag, first_prediction_idx=boundary)
    for kind in ("encoder", "prediction"):
        maximum = params[f"max_{kind}_length"]
        minimum = params.get(f"min_{kind}_length") or maximum
        if kind == "prediction" and stage in ("prediction", "evaluation"):
            minimum = maximum
        requirements[kind] = (minimum, maximum)
    report = Coverage(stage, list(sources), requirements, dict(excluded))
    if dataset is not None:
        for row in dataset.decoded_index.itertuples(index=False, name=None):
            key = tuple(row[:len(groups)])
            start, last, first = row[-3:]
            origin = calendar.date(first - 1)
            report.counts[key] = report.counts.get(key, 0) + 1
            report.windows.append(dict(group=key, forecast_origin=origin,
                                       history_start=calendar.date(start), length=last-first+1))
            if stage == "prediction":
                continue
            report.labels += (last-first+1) * len(dataset.target_names)
            source = sources[key]
            for idx in range(first, last+1):
                if idx not in source.index:
                    previous = source.iloc[source.index.searchsorted(idx)-1]
                    for target in dataset.target_names:
                        report.fills.append(dict(
                            stage=stage, group=key, kpi=target, timestamp=calendar.date(idx),
                            forecast_origin=origin, horizon=idx-first+1,
                            label=previous[target], method="forward_fill",
                        ))
    for key, rows in sources.items():
        if key not in report.counts and key not in report.excluded:
            first, last = rows.index.min(), rows.index.max()
            if boundary is not None and last < boundary + requirements["prediction"][0] - 1:
                reason = "insufficient forecast coverage after split"
            elif len(rows) <= lag:
                reason = "insufficient source rows for lags"
            else:
                reason = "insufficient history or forecast coverage"
            report.excluded[key] = dict(reason=reason, observations=len(rows),
                                        first=first, last=last)
    logging.getLogger(__name__).info("%s exclusions=%s", report.summary, report.excluded)
    if not report.counts:
        raise NoEligibleWindows(report)
    return report
