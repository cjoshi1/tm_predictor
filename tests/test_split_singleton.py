"""T-SPLIT-8. A one-observation series older than the validation history window."""

import pandas as pd

from tm_predictor.data import GroupNormalizer


def test_split8_early_singleton(pipeline, series):
    # The only row of "old" precedes boundary - max_encoder_length, so validation never sees it.
    df = pd.concat([series(end=24), series("old", 1, 1, shift=500)])
    p = pipeline(target_normalizer=GroupNormalizer(groups=["store"]))
    split = p.fit(df, val_split_date="2024-01-15")
    assert split.training.report.excluded[("old",)] == dict(
        observations=1, minimum=2, reason="per-series standard normalization")
    assert set(split.validation.report.counts) == {("a",)}
    assert ("old",) in split.validation.report.excluded
