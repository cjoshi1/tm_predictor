"""Shared calendar and column preparation before PF window construction."""

from dataclasses import dataclass
from numbers import Number
import re

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_complex_dtype, is_numeric_dtype


def timestamp(value):
    if isinstance(value, Number) or value is None or pd.isna(value):
        raise ValueError(f"Expected a nonmissing timestamp, got {value!r}")
    try:
        result = pd.Timestamp(value)
    except (TypeError, OverflowError, ValueError) as error:
        raise ValueError(f"Invalid timestamp {value!r}") from error
    if pd.isna(result) or result.tz is not None:
        raise ValueError(f"Expected timezone-naive timestamp, got {value!r}")
    return result


@dataclass(frozen=True)
class Calendar:
    origin: pd.Timestamp
    freq: str

    def __post_init__(self):
        pattern = r"(?:[1-9][0-9]*)?(?:min|h|D)|W-[A-Z]{3}|MS|[QY]S(?:-[A-Z]{3})?"
        if not isinstance(self.freq, str) or not re.fullmatch(pattern, self.freq):
            raise ValueError(f"Unsupported frequency {self.freq!r}")
        offset = pd.tseries.frequencies.to_offset(self.freq)
        origin = timestamp(self.origin)
        object.__setattr__(self, "origin", origin)
        object.__setattr__(self, "_offset", offset)
        unit = re.sub(r"^\d+", "", self.freq)
        aligned = origin.floor(unit) == origin if unit in ("min", "h", "D") else (
            origin == origin.normalize() and offset.is_on_offset(origin)
        )
        if not aligned:
            raise ValueError(f"Invalid origin {origin} for {self.freq}")

    def index(self, value):
        value = timestamp(value)
        if self.freq.startswith(("MS", "QS", "YS")):
            months = (value.year - self.origin.year) * 12 + value.month - self.origin.month
            steps = months // {"M": 1, "Q": 3, "Y": 12}[self.freq[0]]
        else:
            delta = pd.Timedelta(days=7) if self.freq.startswith("W-") else pd.Timedelta(self._offset.n, unit=self._offset.name)
            steps = (value - self.origin) // delta
        if self.date(steps) != value:
            raise ValueError(f"{value} is off the {self.freq} grid")
        return int(steps)

    def date(self, index):
        return self.origin + int(index) * self._offset

    @property
    def metadata(self):
        name = self._offset.name
        return dict(time_idx_origin_date=self.origin.isoformat(), freq=self._offset.freqstr,
                    multiplier=self._offset.n, anchor=name.partition("-")[2] or None,
                    alignment="start", timezone="naive")


def index_frame(frame, time_col, group_ids, freq, calendar=None):
    data = frame.copy()
    if data.empty:
        raise ValueError("Empty time series")
    for field in group_ids:
        if data[field].isna().any():
            raise ValueError(f"Missing group key {field}")
    dates = data[time_col].map(timestamp)
    calendar = calendar or Calendar(dates.min(), freq)
    data[time_col] = dates
    data["time_idx"] = dates.map(calendar.index)
    keys = [*group_ids, "time_idx"]
    if data.duplicated(keys).any():
        raise ValueError(f"Duplicate group/time key {keys}")
    return data.sort_values(keys, ignore_index=True), calendar


def categorical(series):
    missing = series.isna()
    values = series[~missing]
    strings = values.astype(str)
    if (strings == "nan").any():
        raise ValueError(f"{series.name}: reserved category 'nan'")
    seen = {}
    for value, label in zip(values, strings):
        if seen.setdefault(label, value) != value:
            raise ValueError(f"{series.name}: conflicting category {label!r}")
    return strings.reindex(series.index, fill_value="nan")


def prepare_columns(data, params, copies):
    """Modify only the sorted working copy."""
    for source, feature in copies.items():
        data[feature] = data[source]
    for role in ("static_categoricals", "time_varying_known_categoricals",
                 "time_varying_unknown_categoricals"):
        for field in params.get(role) or ():
            if field not in data:
                raise ValueError(f"Missing categorical column {field}")
            data[field] = categorical(data[field])
    targets = params["target"]
    targets = [targets] if isinstance(targets, str) else targets
    history = [c for c in params["time_varying_unknown_reals"] if c not in targets]
    if history:
        data[history] = data.groupby(params["group_ids"], observed=True)[history].ffill()
    for field in [*targets, *history, *(params.get("static_reals") or ()),
                  *(params.get("time_varying_known_reals") or ())]:
        s = data[field]
        if (not is_numeric_dtype(s) or is_bool_dtype(s) or is_complex_dtype(s)
                or s.isna().any() or not np.isfinite(s).all()):
            raise ValueError(f"{field} requires finite numerical values")
        if field in targets and pd.api.types.is_integer_dtype(s):
            data[field] = s.astype("float64")
